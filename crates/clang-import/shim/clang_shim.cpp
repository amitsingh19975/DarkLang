#include "clang_shim.h"

#include <clang/AST/ASTContext.h>
#include <clang/AST/Attr.h>
#include <clang/AST/Decl.h>
#include <clang/AST/DeclCXX.h>
#include <clang/AST/Mangle.h>
#include <clang/AST/RecordLayout.h>
#include <clang/AST/Type.h>
#include <clang/Basic/Diagnostic.h>
#include <clang/Basic/SourceManager.h>
#include <clang/Frontend/ASTUnit.h>
#include <clang/Frontend/TextDiagnosticBuffer.h>
#include <clang/Lex/Lexer.h>
#include <clang/Lex/MacroInfo.h>
#include <clang/Lex/Preprocessor.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using namespace clang;

namespace {

struct Extractor {
    ASTContext &Ctx;
    SourceManager &SM;
    Preprocessor &PP;
    std::unique_ptr<MangleContext> Mangle;

    /// Maps canonical anonymous TagDecl* -> typedef name (e.g. `typedef struct { ... } Foo;`).
    llvm::DenseMap<const TagDecl *, std::string> TagNames;
    unsigned AnonCounter = 0;
    std::unordered_set<std::string> EmittedRecords;
    std::unordered_set<std::string> EmittedEnums;

    Extractor(ASTContext &C, Preprocessor &P)
        : Ctx(C), SM(C.getSourceManager()), PP(P), Mangle(C.createMangleContext()) {}

    std::string resolveTagName(const TagDecl *TD) {
        if (!TD) return "";
        const TagDecl *Canon = TD->getCanonicalDecl();
        if (!Canon->getName().empty()) {
            return Canon->getName().str();
        }
        auto It = TagNames.find(Canon);
        if (It != TagNames.end()) {
            return It->second;
        }
        std::string Gen = "__anon_" + std::to_string(AnonCounter++);
        TagNames[Canon] = Gen;
        return Gen;
    }

    void collectTypedefTagNames(const DeclContext *DC) {
        for (const Decl *D : DC->decls()) {
            if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                QualType Underlying = TD->getUnderlyingType();
                if (const auto *TT = Underlying->getAs<TagType>()) {
                    const TagDecl *Tag = TT->getDecl()->getCanonicalDecl();
                    if (Tag->getName().empty() && !TD->getName().empty()) {
                        if (TagNames.find(Tag) == TagNames.end()) {
                            TagNames[Tag] = TD->getName().str();
                        }
                    }
                }
            }
        }
    }

    std::string linkSymbolOf(const FunctionDecl *FD) {
        if (const auto *Asm = FD->getAttr<AsmLabelAttr>()) {
            llvm::StringRef L = Asm->getLabel();
            // Clang prefixes literal assembly names with '\x01' or '_' depending on platform;
            // on macOS C symbols get an implicit leading '_', so strip a leading '_' from asm labels.
            if (L.starts_with("\x01")) {
                L = L.drop_front(1);
            }
#if defined(__APPLE__)
            if (L.starts_with("_")) {
                L = L.drop_front(1);
            }
#endif
            return L.str();
        }
        if (FD->isExternC() || !Ctx.getLangOpts().CPlusPlus) {
            return FD->getNameAsString();
        }
        if (Mangle && Mangle->shouldMangleDeclName(FD)) {
            std::string Out;
            llvm::raw_string_ostream OS(Out);
            Mangle->mangleName(FD, OS);
            return Out;
        }
        return FD->getNameAsString();
    }

    void writeTypeBody(llvm::json::OStream &J, QualType Desugared, bool IsConst) {
        if (Desugared->isVoidType()) {
            J.object([&] { J.attribute("kind", "void"); });
            return;
        }
        if (Desugared->isBooleanType()) {
            J.object([&] { J.attribute("kind", "bool"); });
            return;
        }
        if (const auto *BT = dyn_cast<BuiltinType>(Desugared.getTypePtr())) {
            if (BT->isInteger()) {
                uint64_t Bits = Ctx.getTypeSize(Desugared);
                bool Signed = BT->isSignedInteger();
                bool IsChar = BT->getKind() == BuiltinType::Char_S || BT->getKind() == BuiltinType::Char_U;
                J.object([&] {
                    J.attribute("kind", "int");
                    J.attribute("bits", static_cast<int64_t>(Bits));
                    J.attribute("signed", Signed);
                    if (IsChar) J.attribute("is_char", true);
                });
                return;
            }
            if (BT->isFloatingPoint()) {
                uint64_t Bits = Ctx.getTypeSize(Desugared);
                J.object([&] {
                    J.attribute("kind", "float");
                    J.attribute("bits", static_cast<int64_t>(Bits));
                });
                return;
            }
        }
        if (const auto *PT = dyn_cast<PointerType>(Desugared.getTypePtr())) {
            QualType Pointee = PT->getPointeeType();
            QualType CanonPointee = Pointee.getCanonicalType();
            if (const auto *FPT = dyn_cast<FunctionProtoType>(CanonPointee.getTypePtr())) {
                J.object([&] {
                    J.attribute("kind", "fn_ptr");
                    J.attribute("variadic", FPT->isVariadic());
                    J.attributeBegin("ret");
                    writeTypeBody(J, FPT->getReturnType().getCanonicalType(), FPT->getReturnType().isConstQualified());
                    J.attributeEnd();
                    J.attributeArray("params", [&] {
                        for (QualType ArgTy : FPT->param_types()) {
                            writeTypeBody(J, ArgTy.getCanonicalType(), ArgTy.isConstQualified());
                        }
                    });
                });
                return;
            }
            if (isa<FunctionNoProtoType>(CanonPointee.getTypePtr())) {
                J.object([&] {
                    J.attribute("kind", "opaque_ptr");
                    J.attribute("is_const", Pointee.isConstQualified());
                });
                return;
            }
            J.object([&] {
                J.attribute("kind", "ptr");
                J.attribute("is_const", Pointee.isConstQualified());
                J.attributeBegin("pointee");
                writeTypeBody(J, CanonPointee, Pointee.isConstQualified());
                J.attributeEnd();
            });
            return;
        }
        if (const auto *CAT = dyn_cast<ConstantArrayType>(Desugared.getTypePtr())) {
            J.object([&] {
                J.attribute("kind", "array");
                J.attribute("len", static_cast<int64_t>(CAT->getZExtSize()));
                J.attributeBegin("elem");
                writeTypeBody(J, CAT->getElementType().getCanonicalType(), CAT->getElementType().isConstQualified());
                J.attributeEnd();
            });
            return;
        }
        if (const auto *IAT = dyn_cast<IncompleteArrayType>(Desugared.getTypePtr())) {
            J.object([&] {
                J.attribute("kind", "ptr");
                J.attribute("is_const", IAT->getElementType().isConstQualified());
                J.attributeBegin("pointee");
                writeTypeBody(J, IAT->getElementType().getCanonicalType(), IAT->getElementType().isConstQualified());
                J.attributeEnd();
            });
            return;
        }
        if (const auto *RT = dyn_cast<RecordType>(Desugared.getTypePtr())) {
            const RecordDecl *RD = cast<RecordDecl>(RT->getDecl()->getCanonicalDecl());
            std::string Name = resolveTagName(RD);
            J.object([&] {
                J.attribute("kind", "record");
                J.attribute("name", Name);
                J.attribute("is_union", RD->isUnion());
            });
            return;
        }
        if (const auto *ET = dyn_cast<EnumType>(Desugared.getTypePtr())) {
            const EnumDecl *ED = ET->getDecl()->getCanonicalDecl();
            std::string Name = resolveTagName(ED);
            QualType IntTy = ED->getIntegerType();
            uint64_t Bits = IntTy.isNull() ? 32 : Ctx.getTypeSize(IntTy);
            bool Signed = IntTy.isNull() ? true : IntTy->isSignedIntegerType();
            J.object([&] {
                J.attribute("kind", "enum");
                J.attribute("name", Name);
                J.attribute("bits", static_cast<int64_t>(Bits));
                J.attribute("signed", Signed);
            });
            return;
        }
        (void)IsConst;
        // Fallback: represent unfamiliar exotic types (e.g. va_list, complex, vectors) by byte size or opaque.
        if (!Desugared->isIncompleteType() && !Desugared->isFunctionType() && !Desugared->isDependentType()) {
            uint64_t Size = Ctx.getTypeSizeInChars(Desugared).getQuantity();
            uint64_t Align = Ctx.getTypeAlignInChars(Desugared).getQuantity();
            J.object([&] {
                J.attribute("kind", "opaque_sized");
                J.attribute("size", static_cast<int64_t>(Size));
                J.attribute("align", static_cast<int64_t>(Align));
            });
        } else {
            J.object([&] { J.attribute("kind", "opaque_ptr"); });
        }
    }

    void writeRecordDecl(llvm::json::OStream &J, const RecordDecl *RD) {
        const RecordDecl *Def = RD->getDefinition();
        const RecordDecl *Target = Def ? Def : cast<RecordDecl>(RD->getCanonicalDecl());
        std::string Name = resolveTagName(Target);
        if (Name.empty() || !EmittedRecords.insert(Name).second) {
            return;
        }

        // First recursively emit any nested named/anonymous record definitions inside fields!
        if (Def) {
            for (const FieldDecl *FD : Def->fields()) {
                emitReferencedRecordTypes(J, FD->getType());
            }
        }

        J.object([&] {
            J.attribute("name", Name);
            J.attribute("is_union", Target->isUnion());
            J.attribute("has_tag", !Target->getName().empty());
            J.attribute("is_complete", Def != nullptr);
            J.attribute("is_packed", Target->hasAttr<PackedAttr>());
            if (Def && !Def->isInvalidDecl() && !Def->isDependentType()) {
                const ASTRecordLayout &Layout = Ctx.getASTRecordLayout(Def);
                J.attribute("size", static_cast<int64_t>(Layout.getSize().getQuantity()));
                J.attribute("align", static_cast<int64_t>(Layout.getAlignment().getQuantity()));
                J.attributeArray("fields", [&] {
                    unsigned Idx = 0;
                    for (const FieldDecl *FD : Def->fields()) {
                        J.object([&] {
                            J.attribute("name", FD->getNameAsString());
                            J.attribute("offset_bits", static_cast<int64_t>(Layout.getFieldOffset(Idx)));
                            J.attribute("is_bitfield", FD->isBitField());
                            if (FD->isBitField()) {
                                J.attribute("bit_width", static_cast<int64_t>(FD->getBitWidthValue()));
                            }
                            J.attributeBegin("type");
                            writeTypeBody(J, FD->getType().getCanonicalType(), FD->getType().isConstQualified());
                            J.attributeEnd();
                        });
                        ++Idx;
                    }
                });
            } else {
                J.attribute("size", static_cast<int64_t>(0));
                J.attribute("align", static_cast<int64_t>(1));
                J.attributeArray("fields", [&] {});
            }
        });
    }

    void emitReferencedRecordTypes(llvm::json::OStream &J, QualType QT) {
        QualType Canon = QT.getCanonicalType();
        if (const auto *CAT = dyn_cast<ConstantArrayType>(Canon.getTypePtr())) {
            emitReferencedRecordTypes(J, CAT->getElementType());
        } else if (const auto *RT = dyn_cast<RecordType>(Canon.getTypePtr())) {
            const RecordDecl *RD = RT->getDecl();
            if (RD->getName().empty()) {
                writeRecordDecl(J, RD);
            }
        }
    }

    void writeEnumDecl(llvm::json::OStream &J, const EnumDecl *ED) {
        const EnumDecl *Def = ED->getDefinition();
        if (!Def) return;
        std::string Name = resolveTagName(Def);
        if (!Name.empty() && !EmittedEnums.insert(Name).second) {
            return;
        }
        QualType IntTy = Def->getIntegerType();
        uint64_t Bits = IntTy.isNull() ? 32 : Ctx.getTypeSize(IntTy);
        bool Signed = IntTy.isNull() ? true : IntTy->isSignedIntegerType();
        J.object([&] {
            J.attribute("name", Name);
            J.attribute("bits", static_cast<int64_t>(Bits));
            J.attribute("signed", Signed);
            J.attributeArray("values", [&] {
                for (const EnumConstantDecl *ECD : Def->enumerators()) {
                    J.object([&] {
                        J.attribute("name", ECD->getNameAsString());
                        llvm::APSInt Val = ECD->getInitVal();
                        llvm::SmallString<40> Str;
                        Val.toString(Str);
                        J.attribute("value", Str.str());
                    });
                }
            });
        });
    }

    void writeMacros(llvm::json::OStream &J) {
        for (const auto &Entry : PP.macros()) {
            const IdentifierInfo *II = Entry.first;
            if (!II) continue;
            llvm::StringRef Name = II->getName();
            if (Name.empty() || Name.starts_with("__")) continue;
            const MacroDirective *MD = Entry.second.getLatest();
            if (!MD || MD->getKind() != MacroDirective::MD_Define) continue;
            const MacroInfo *MI = MD->getMacroInfo();
            if (!MI || MI->isBuiltinMacro() || MI->isVariadic()) continue;
            SourceLocation Loc = MI->getDefinitionLoc();
            if (Loc.isInvalid() || SM.isWrittenInBuiltinFile(Loc) || SM.isWrittenInCommandLineFile(Loc)) {
                continue;
            }
            if (MI->getNumTokens() == 0) continue; // skip include guards / empty flag defines

            J.object([&] {
                J.attribute("name", Name);
                J.attribute("is_fn", MI->isFunctionLike());
                if (MI->isFunctionLike()) {
                    J.attributeArray("params", [&] {
                        for (const IdentifierInfo *P : MI->params()) {
                            J.value(P ? P->getName() : "");
                        }
                    });
                }
                J.attributeArray("tokens", [&] {
                    for (const Token &Tok : MI->tokens()) {
                        std::string Spelling = PP.getSpelling(Tok);
                        J.object([&] {
                            J.attribute("text", Spelling);
                            J.attribute("space", Tok.hasLeadingSpace());
                            const char *Kind = "punct";
                            if (Tok.isAnyIdentifier()) Kind = "ident";
                            else if (Tok.is(tok::numeric_constant)) Kind = "number";
                            else if (tok::isStringLiteral(Tok.getKind())) Kind = "string";
                            else if (Tok.is(tok::char_constant) || Tok.is(tok::wide_char_constant) ||
                                     Tok.is(tok::utf8_char_constant)) Kind = "char";
                            J.attribute("kind", Kind);
                        });
                    }
                });
            });
        }
    }

    void extractAll(llvm::json::OStream &J) {
        const TranslationUnitDecl *TU = Ctx.getTranslationUnitDecl();
        collectTypedefTagNames(TU);

        J.object([&] {
            J.attribute("pointer_bits", static_cast<int64_t>(Ctx.getTypeSize(Ctx.VoidPtrTy)));

            J.attributeArray("records", [&] {
                for (const Decl *D : TU->decls()) {
                    if (const auto *RD = dyn_cast<RecordDecl>(D)) {
                        writeRecordDecl(J, RD);
                    } else if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                        QualType U = TD->getUnderlyingType();
                        if (const auto *RT = U->getAs<RecordType>()) {
                            writeRecordDecl(J, RT->getDecl());
                        }
                    }
                }
            });

            J.attributeArray("enums", [&] {
                for (const Decl *D : TU->decls()) {
                    if (const auto *ED = dyn_cast<EnumDecl>(D)) {
                        writeEnumDecl(J, ED);
                    } else if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                        QualType U = TD->getUnderlyingType();
                        if (const auto *ETy = U->getAs<EnumType>()) {
                            writeEnumDecl(J, ETy->getDecl());
                        }
                    }
                }
            });

            J.attributeArray("typedefs", [&] {
                std::unordered_set<std::string> SeenTypedefs;
                for (const Decl *D : TU->decls()) {
                    const auto *TD = dyn_cast<TypedefNameDecl>(D);
                    if (!TD || TD->isImplicit()) continue;
                    std::string Name = TD->getNameAsString();
                    if (Name.empty() || llvm::StringRef(Name).starts_with("__") || !SeenTypedefs.insert(Name).second) {
                        continue;
                    }
                    QualType Canon = TD->getUnderlyingType().getCanonicalType();
                    // Skip redundant `typedef struct Foo Foo;` / `typedef enum Bar Bar;`
                    if (const auto *RT = dyn_cast<RecordType>(Canon.getTypePtr())) {
                        if (resolveTagName(RT->getDecl()) == Name) continue;
                    }
                    if (const auto *ET = dyn_cast<EnumType>(Canon.getTypePtr())) {
                        if (resolveTagName(ET->getDecl()) == Name) continue;
                    }
                    J.object([&] {
                        J.attribute("name", Name);
                        J.attributeBegin("type");
                        writeTypeBody(J, Canon, TD->getUnderlyingType().isConstQualified());
                        J.attributeEnd();
                    });
                }
            });

            J.attributeArray("functions", [&] {
                std::unordered_set<std::string> SeenFns;
                for (const Decl *D : TU->decls()) {
                    const auto *FD = dyn_cast<FunctionDecl>(D);
                    if (!FD || FD->isImplicit() || FD->isDeleted()) continue;
                    const FunctionDecl *Def = nullptr;
                    bool HasBody = FD->hasBody(Def);
                    const FunctionDecl *Use = Def ? Def : FD;
                    std::string Name = Use->getNameAsString();
                    if (Name.empty() || llvm::StringRef(Name).starts_with("__builtin_") || !SeenFns.insert(Name).second) {
                        continue;
                    }
                    bool IsStatic = Use->getStorageClass() == SC_Static;
                    bool IsInline = Use->isInlined() || HasBody;
                    bool InSys = SM.isInSystemHeader(Use->getLocation());
                    // Skip private non-inline static helpers in system headers
                    if (IsStatic && !IsInline) continue;

                    J.object([&] {
                        J.attribute("name", Name);
                        J.attribute("symbol", linkSymbolOf(Use));
                        J.attribute("variadic", Use->isVariadic());
                        J.attribute("is_inline", IsInline);
                        J.attribute("is_static", IsStatic);
                        J.attribute("has_body", HasBody);
                        J.attribute("in_system_header", InSys);
                        J.attributeBegin("ret");
                        writeTypeBody(J, Use->getReturnType().getCanonicalType(), Use->getReturnType().isConstQualified());
                        J.attributeEnd();
                        J.attributeArray("params", [&] {
                            unsigned PIdx = 0;
                            for (const ParmVarDecl *PVD : Use->parameters()) {
                                J.object([&] {
                                    std::string PName = PVD->getNameAsString();
                                    if (PName.empty()) PName = "arg" + std::to_string(PIdx);
                                    J.attribute("name", PName);
                                    J.attributeBegin("type");
                                    writeTypeBody(J, PVD->getType().getCanonicalType(), PVD->getType().isConstQualified());
                                    J.attributeEnd();
                                });
                                ++PIdx;
                            }
                        });
                    });
                }
            });

            J.attributeArray("macros", [&] { writeMacros(J); });
        });
    }
};

DarkClangResult makeResult(bool Ok, const std::string &Text) {
    char *Buf = static_cast<char *>(std::malloc(Text.size() + 1));
    if (!Buf) {
        return DarkClangResult{0, nullptr, 0};
    }
    std::memcpy(Buf, Text.data(), Text.size());
    Buf[Text.size()] = '\0';
    return DarkClangResult{Ok ? 1 : 0, Buf, Text.size()};
}

} // namespace

extern "C" {

DarkClangResult dark_clang_import(
    const char *filename,
    const char *code,
    size_t code_len,
    const char *const *argv,
    size_t argc
) {
    std::vector<std::string> Args;
    Args.reserve(argc + 2);
    for (size_t i = 0; i < argc; ++i) {
        if (argv[i]) Args.emplace_back(argv[i]);
    }

    auto DiagBuf = std::make_unique<TextDiagnosticBuffer>();
    std::unique_ptr<ASTUnit> AST = tooling::buildASTFromCodeWithArgs(
        llvm::StringRef(code ? code : "", code_len),
        Args,
        filename ? filename : "dark_c_import.c",
        "dark-clang-import",
        std::make_shared<PCHContainerOperations>(),
        tooling::getClangStripDependencyFileAdjuster(),
        tooling::FileContentMappings(),
        DiagBuf.get()
    );

    if (!AST || DiagBuf->getNumErrors() > 0) {
        std::string Err;
        llvm::raw_string_ostream OS(Err);
        for (auto It = DiagBuf->err_begin(); It != DiagBuf->err_end(); ++It) {
            OS << It->second << "\n";
        }
        if (Err.empty()) {
            Err = "clang failed to parse C header";
        }
        return makeResult(false, Err);
    }

    std::string Json;
    llvm::raw_string_ostream OS(Json);
    llvm::json::OStream J(OS);
    Extractor Ex(AST->getASTContext(), AST->getPreprocessor());
    Ex.extractAll(J);
    OS.flush();
    return makeResult(true, Json);
}

void dark_clang_free_result(DarkClangResult res) {
    std::free(res.data);
}

} // extern "C"
