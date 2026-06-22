//! A live reactive TUI: a counter you drive from the keyboard/mouse.
//!
//!   cargo run -p dark-lang-tlayout --example counter --features live
//!
//! Enter / click the button → +1 (signal → dyn_text auto-updates). `q` or Ctrl-C quits.

use dark_lang_tlayout::events::{Event, KeyCode, Mods};
use dark_lang_tlayout::layout::StackLayout;
use dark_lang_tlayout::live;
use dark_lang_tlayout::reactive::create_signal;
use dark_lang_tlayout::view::{App, button, dyn_text, stack};

fn main() -> std::io::Result<()> {
    let count = create_signal(0i32);

    let app = App::new(stack(
        StackLayout::vertical().gap(1),
        vec![
            dyn_text(move || format!("count: {}   (Enter/click +1, q quit)", count.get())),
            button("increment", move |_ctx| count.update(|c| *c += 1)),
        ],
    ));

    // No auto-focus (no ring on load). Tab to focus the button, then Enter; or click it.
    live::run(&app, |ev| {
        matches!(
            ev,
            Event::Key(k)
                if k.code == KeyCode::Char('q')
                    || (k.code == KeyCode::Char('c') && k.mods.contains(Mods::CTRL))
        )
    })
}
