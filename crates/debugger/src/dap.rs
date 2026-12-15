//! Debug Adapter Protocol (DAP) JSON-RPC server over `Content-Length` framed streams.
//!
//! Works with Neovim (`nvim-dap`), VS Code, Zed, and any DAP-compliant editor via `dark debug --dap`.

use std::{
    io::{self, BufRead, Write},
    sync::Arc,
    time::Duration,
};

use dark_lang_dil::vm::{Value, Vm};
use serde_json::{Value as Json, json};

use crate::{
    engine::{Breakpoint, Engine, Hook, Mode, Target, demangle_function},
    pretty,
    view::View,
};

/// Reads one `Content-Length`-framed DAP JSON message. Returns `Ok(None)` on clean EOF.
pub fn read_message<R: BufRead>(r: &mut R) -> io::Result<Option<Json>> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().ok();
        }
    }
    let Some(len) = content_length else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing Content-Length header",
        ));
    };
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    let msg: Json = serde_json::from_slice(&body)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(msg))
}

/// Writes one `Content-Length`-framed DAP JSON message.
pub fn write_message<W: Write>(w: &mut W, msg: &Json) -> io::Result<()> {
    let body = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write!(w, "Content-Length: {}\r\n\r\n", body.len())?;
    w.write_all(&body)?;
    w.flush()
}

struct DapServer<'a, W: Write> {
    engine: Arc<Engine>,
    writer: &'a mut W,
    seq: u64,
}

impl<'a, W: Write> DapServer<'a, W> {
    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    fn send_event(&mut self, event: &str, body: Json) -> io::Result<()> {
        let seq = self.next_seq();
        write_message(
            self.writer,
            &json!({
                "seq": seq,
                "type": "event",
                "event": event,
                "body": body,
            }),
        )
    }

    fn send_response(&mut self, req_seq: u64, command: &str, body: Json) -> io::Result<()> {
        let seq = self.next_seq();
        write_message(
            self.writer,
            &json!({
                "seq": seq,
                "type": "response",
                "request_seq": req_seq,
                "success": true,
                "command": command,
                "body": body,
            }),
        )
    }

    fn send_error(&mut self, req_seq: u64, command: &str, message: &str) -> io::Result<()> {
        let seq = self.next_seq();
        write_message(
            self.writer,
            &json!({
                "seq": seq,
                "type": "response",
                "request_seq": req_seq,
                "success": false,
                "command": command,
                "message": message,
            }),
        )
    }

    /// Waits until `stops > prev_stops` or the program has exited, then emits the matching DAP event.
    fn wait_and_notify_stop(&mut self, prev_stops: u64, default_reason: &str) -> io::Result<()> {
        loop {
            let state = {
                let inner = self.engine.lock();
                if inner.exited.is_some() {
                    Some(Err(inner.exited.clone().unwrap_or_default()))
                } else if inner.stopped.is_some() && inner.stops > prev_stops {
                    let tid = inner.selected.unwrap_or(1);
                    let reason = inner
                        .threads
                        .get(&tid)
                        .and_then(|t| t.reason.clone())
                        .unwrap_or_else(|| default_reason.to_owned());
                    Some(Ok((tid, reason)))
                } else {
                    None
                }
            };
            match state {
                Some(Ok((tid, reason))) => {
                    let dap_reason = if reason.contains("breakpoint") {
                        "breakpoint"
                    } else if reason.contains("watch") {
                        "data breakpoint"
                    } else if reason.contains("step") {
                        "step"
                    } else {
                        default_reason
                    };
                    return self.send_event(
                        "stopped",
                        json!({
                            "reason": dap_reason,
                            "description": reason,
                            "threadId": tid,
                            "allThreadsStopped": true,
                        }),
                    );
                }
                Some(Err(exit_msg)) => {
                    self.send_event("output", json!({ "category": "console", "output": format!("{exit_msg}\n") }))?;
                    self.send_event("exited", json!({ "exitCode": 0 }))?;
                    return self.send_event("terminated", json!({}));
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }
}

/// Runs a DAP server for `vm` executing `function(args)` over `reader` / `writer`.
pub fn serve_vm<R: BufRead, W: Write>(
    vm: Arc<Vm>,
    function: String,
    args: Vec<Value>,
    is_dark: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<Result<Value, String>, String> {
    let engine = Arc::new(Engine::new());
    engine.with(|i| {
        i.vm = Some((*vm).clone());
        i.source_is_ir = !is_dark;
        i.view = if is_dark { View::Source } else { View::Ir };
    });
    vm.set_debugger(Some(Arc::new(Hook(Arc::clone(&engine)))));

    let vm_bg = Arc::clone(&vm);
    let eng_bg = Arc::clone(&engine);
    let func_bg = function.clone();
    let worker = std::thread::spawn(move || {
        let res = vm_bg.call(&func_bg, &args);
        let msg = match &res {
            Ok(v) => format!("{func_bg} = {v:?}"),
            Err(e) => format!("{func_bg} failed: {e}"),
        };
        eng_bg.with(|i| {
            i.exited = Some(msg);
            i.version += 1;
        });
        res
    });

    let mut srv = DapServer {
        engine: Arc::clone(&engine),
        writer,
        seq: 0,
    };

    loop {
        let msg = match read_message(reader) {
            Ok(Some(m)) => m,
            Ok(None) => break,
            Err(e) => {
                engine.with(|i| {
                    i.quit = true;
                    let _ = i.resume(Mode::Run);
                });
                let _ = worker.join();
                return Err(format!("DAP read error: {e}"));
            }
        };

        let req_seq = msg.get("seq").and_then(Json::as_u64).unwrap_or(0);
        let cmd = msg
            .get("command")
            .and_then(Json::as_str)
            .unwrap_or("");
        let req_args = msg.get("arguments").cloned().unwrap_or(Json::Null);

        let res: io::Result<bool> = (|| match cmd {
            "initialize" => {
                srv.send_response(
                    req_seq,
                    cmd,
                    json!({
                        "supportsConfigurationDoneRequest": true,
                        "supportsEvaluateForHovers": true,
                        "supportsConditionalBreakpoints": true,
                        "supportsFunctionBreakpoints": true,
                        "supportsStepBack": false,
                    }),
                )?;
                srv.send_event("initialized", json!({}))?;
                Ok(false)
            }
            "launch" | "attach" => {
                srv.send_response(req_seq, cmd, json!({}))?;
                Ok(false)
            }
            "setBreakpoints" => {
                let path = req_args
                    .pointer("/source/path")
                    .and_then(Json::as_str)
                    .or_else(|| req_args.pointer("/source/name").and_then(Json::as_str))
                    .unwrap_or("")
                    .to_owned();
                let bps = req_args
                    .get("breakpoints")
                    .and_then(Json::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut verified = Vec::new();
                {
                    let mut inner = srv.engine.lock();
                    inner.breaks.retain(|b| {
                        !matches!(&b.target, Target::SourceLine { file, .. } if file == &path)
                    });
                    for bp in bps {
                        let line_1 = bp.get("line").and_then(Json::as_u64).unwrap_or(1) as usize;
                        let cond = bp
                            .get("condition")
                            .and_then(Json::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .map(str::to_owned);
                        let id = inner.new_id();
                        inner.breaks.push(Breakpoint {
                            id,
                            target: Target::SourceLine {
                                file: path.clone(),
                                line: line_1.saturating_sub(1),
                            },
                            enabled: true,
                            temp: false,
                            cond,
                            hits: 0,
                            ignore: 0,
                        });
                        verified.push(json!({
                            "id": id,
                            "verified": true,
                            "line": line_1,
                        }));
                    }
                }
                srv.send_response(req_seq, cmd, json!({ "breakpoints": verified }))?;
                Ok(false)
            }
            "setFunctionBreakpoints" => {
                let bps = req_args
                    .get("breakpoints")
                    .and_then(Json::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut verified = Vec::new();
                {
                    let mut inner = srv.engine.lock();
                    inner
                        .breaks
                        .retain(|b| !matches!(&b.target, Target::Function(_)));
                    for bp in bps {
                        let name = bp.get("name").and_then(Json::as_str).unwrap_or("").to_owned();
                        let cond = bp
                            .get("condition")
                            .and_then(Json::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .map(str::to_owned);
                        let id = inner.new_id();
                        inner.breaks.push(Breakpoint {
                            id,
                            target: Target::Function(name),
                            enabled: true,
                            temp: false,
                            cond,
                            hits: 0,
                            ignore: 0,
                        });
                        verified.push(json!({ "id": id, "verified": true }));
                    }
                }
                srv.send_response(req_seq, cmd, json!({ "breakpoints": verified }))?;
                Ok(false)
            }
            "configurationDone" => {
                srv.send_response(req_seq, cmd, json!({}))?;
                srv.wait_and_notify_stop(0, "entry")?;
                Ok(false)
            }
            "threads" => {
                let threads: Vec<Json> = {
                    let inner = srv.engine.lock();
                    if inner.threads.is_empty() {
                        vec![json!({ "id": 1, "name": "main" })]
                    } else {
                        inner
                            .threads
                            .keys()
                            .map(|&id| json!({ "id": id, "name": format!("thread-{id}") }))
                            .collect()
                    }
                };
                srv.send_response(req_seq, cmd, json!({ "threads": threads }))?;
                Ok(false)
            }
            "stackTrace" => {
                let frames: Vec<Json> = {
                    let inner = srv.engine.lock();
                    if let Some(stop) = inner.selected_stop() {
                        stop.frames
                            .iter()
                            .enumerate()
                            .map(|(idx, f)| {
                                let name = if inner.source_is_ir {
                                    f.function.clone()
                                } else {
                                    demangle_function(&f.function).to_owned()
                                };
                                let (file, line) = f
                                    .unit
                                    .source_file_and_line(f.op)
                                    .map(|(p, l)| (p, l + 1))
                                    .unwrap_or_else(|| (f.unit.name().to_owned(), 1));
                                let short = file
                                    .rsplit(['/', '\\'])
                                    .next()
                                    .unwrap_or(&file)
                                    .to_owned();
                                json!({
                                    "id": idx,
                                    "name": name,
                                    "line": line,
                                    "column": 1,
                                    "source": { "name": short, "path": file },
                                })
                            })
                            .collect()
                    } else {
                        Vec::new()
                    }
                };
                let total = frames.len();
                srv.send_response(
                    req_seq,
                    cmd,
                    json!({ "stackFrames": frames, "totalFrames": total }),
                )?;
                Ok(false)
            }
            "scopes" => {
                let frame_id = req_args.get("frameId").and_then(Json::as_u64).unwrap_or(0);
                srv.send_response(
                    req_seq,
                    cmd,
                    json!({
                        "scopes": [{
                            "name": "Locals",
                            "variablesReference": frame_id + 1,
                            "expensive": false,
                        }]
                    }),
                )?;
                Ok(false)
            }
            "variables" => {
                let vref = req_args
                    .get("variablesReference")
                    .and_then(Json::as_u64)
                    .unwrap_or(1);
                let frame_idx = vref.saturating_sub(1) as usize;
                let vars: Vec<Json> = {
                    let inner = srv.engine.lock();
                    if let Some(stop) = inner.selected_stop()
                        && let Some(f) = stop.frames.get(frame_idx)
                    {
                        pretty::frame_locals(f, !inner.source_is_ir)
                            .into_iter()
                            .map(|e| {
                                json!({
                                    "name": e.name,
                                    "value": e.formatted,
                                    "type": e.ty_str,
                                    "variablesReference": 0,
                                })
                            })
                            .collect()
                    } else {
                        Vec::new()
                    }
                };
                srv.send_response(req_seq, cmd, json!({ "variables": vars }))?;
                Ok(false)
            }
            "evaluate" => {
                let expr_str = req_args
                    .get("expression")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .trim();
                let frame_idx = req_args.get("frameId").and_then(Json::as_u64).map(|n| n as usize);
                let eval_res: Result<(String, String), String> = {
                    let mut inner = srv.engine.lock();
                    let saved_frame = inner.frame;
                    if let Some(fi) = frame_idx {
                        inner.frame = fi;
                    }
                    let out = if !inner.source_is_ir
                        && !expr_str.is_empty()
                        && expr_str
                            .strip_prefix('%')
                            .unwrap_or(expr_str)
                            .chars()
                            .all(|c| c.is_alphanumeric() || c == '_')
                        && let Some(stop) = inner.selected_stop()
                        && let Some(f) = stop.frames.get(inner.frame)
                        && let Some((v, ty)) = pretty::lookup_dark(f, expr_str)
                    {
                        Ok((
                            pretty::format_typed(f.unit.module(), f.unit.ctx(), ty, &v, 0),
                            pretty::short_type(&f.unit, ty),
                        ))
                    } else {
                        inner.eval(expr_str).map(|v| {
                            (crate::command::format_value(&v, None), String::new())
                        })
                    };
                    inner.frame = saved_frame;
                    out
                };
                match eval_res {
                    Ok((result, ty)) => {
                        srv.send_response(
                            req_seq,
                            cmd,
                            json!({
                                "result": result,
                                "type": ty,
                                "variablesReference": 0,
                            }),
                        )?;
                    }
                    Err(e) => srv.send_error(req_seq, cmd, &e)?,
                }
                Ok(false)
            }
            "continue" => {
                let mut prev = 0;
                srv.engine.with(|inner| {
                    prev = inner.stops;
                    let _ = inner.resume(Mode::Run);
                });
                srv.send_response(req_seq, cmd, json!({ "allThreadsContinued": true }))?;
                srv.wait_and_notify_stop(prev, "breakpoint")?;
                Ok(false)
            }
            "next" => {
                let mut prev = 0;
                srv.engine.with(|inner| {
                    prev = inner.stops;
                    let mode = if let Some(stop) = inner.selected_stop() {
                        let depth = stop.frames.len() - inner.frame.min(stop.frames.len() - 1);
                        if !inner.source_is_ir {
                            let f = &stop.frames[inner.frame.min(stop.frames.len() - 1)];
                            Mode::NextLine {
                                depth,
                                from_line: f.unit.source_line(f.op),
                            }
                        } else {
                            Mode::Next(depth)
                        }
                    } else {
                        Mode::Step
                    };
                    let _ = inner.resume(mode);
                });
                srv.send_response(req_seq, cmd, json!({}))?;
                srv.wait_and_notify_stop(prev, "step")?;
                Ok(false)
            }
            "stepIn" => {
                let mut prev = 0;
                srv.engine.with(|inner| {
                    prev = inner.stops;
                    let mode = if !inner.source_is_ir
                        && let Some(stop) = inner.selected_stop()
                    {
                        let idx = inner.frame.min(stop.frames.len() - 1);
                        let f = &stop.frames[idx];
                        Mode::StepLine {
                            from_line: f.unit.source_line(f.op),
                            from_depth: stop.frames.len() - idx,
                            skip_stdlib: true,
                        }
                    } else {
                        Mode::Step
                    };
                    let _ = inner.resume(mode);
                });
                srv.send_response(req_seq, cmd, json!({}))?;
                srv.wait_and_notify_stop(prev, "step")?;
                Ok(false)
            }
            "stepOut" => {
                let mut prev = 0;
                srv.engine.with(|inner| {
                    prev = inner.stops;
                    let mode = if let Some(stop) = inner.selected_stop() {
                        let depth = stop.frames.len() - inner.frame.min(stop.frames.len() - 1);
                        if depth > 1 {
                            Mode::Finish(depth)
                        } else {
                            Mode::Run
                        }
                    } else {
                        Mode::Run
                    };
                    let _ = inner.resume(mode);
                });
                srv.send_response(req_seq, cmd, json!({}))?;
                srv.wait_and_notify_stop(prev, "step")?;
                Ok(false)
            }
            "pause" => {
                srv.engine.with(|i| i.interrupt());
                srv.send_response(req_seq, cmd, json!({}))?;
                Ok(false)
            }
            "disconnect" | "terminate" => {
                srv.send_response(req_seq, cmd, json!({}))?;
                srv.engine.with(|i| {
                    i.quit = true;
                    let _ = i.resume(Mode::Run);
                });
                Ok(true)
            }
            _ => {
                srv.send_response(req_seq, cmd, json!({}))?;
                Ok(false)
            }
        })();

        match res {
            Ok(true) => break,
            Ok(false) => {}
            Err(e) => {
                engine.with(|i| {
                    i.quit = true;
                    let _ = i.resume(Mode::Run);
                });
                let _ = worker.join();
                return Err(format!("DAP write error: {e}"));
            }
        }
    }

    engine.with(|i| {
        i.quit = true;
        let _ = i.resume(Mode::Run);
    });
    let res = worker
        .join()
        .map_err(|_| "VM worker thread panicked".to_owned())?;
    Ok(res)
}
