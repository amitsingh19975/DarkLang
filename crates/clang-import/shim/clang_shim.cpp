#include "clang_shim.h"

#include <clang/AST/ASTContext.h>
#include <clang/AST/Attr.h>
#include <clang/AST/Decl.h>
#include <clang/AST/DeclCXX.h>
#include <clang/AST/DeclObjC.h>
#include <clang/AST/DeclTemplate.h>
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
    bool IsCpp;
    bool IsObjC;

    /// Maps canonical anonymous TagDecl* or user-aliased ClassTemplateSpecializationDecl* -> alias name.
    llvm::DenseMap<const TagDecl *, std::string> TagNames;
    /// Maps canonical TagDecl* -> exact C++ type spelling when aliased (e.g. `IntVec` or `math::IntBox`).
    llvm::DenseMap<const TagDecl *, std::string> AliasCppNames;
    unsigned AnonCounter = 0;
    std::unordered_set<std::string> EmittedRecords;
    std::unordered_set<std::string> EmittedEnums;
    std::unordered_set<std::string> WantedObjC;
    std::vector<std::string> WantedFrameworks;
    std::vector<std::string> WantedHeaders;

    Extractor(ASTContext &C, Preprocessor &P)
        : Ctx(C),
          SM(C.getSourceManager()),
          PP(P),
          Mangle(C.createMangleContext()),
          IsCpp(C.getLangOpts().CPlusPlus),
          IsObjC(C.getLangOpts().ObjC) {}

    void collectObjCFilters() {
        if (!IsObjC) return;
        for (const auto &Entry : PP.macros()) {
            const IdentifierInfo *II = Entry.first;
            if (!II) continue;
            llvm::StringRef Name = II->getName();
            if (Name.starts_with("__DARK_OBJC_WANT_")) {
                WantedObjC.insert(Name.drop_front(strlen("__DARK_OBJC_WANT_")).str());
            } else if (Name.starts_with("__DARK_OBJC_FW_")) {
                WantedFrameworks.push_back("/" + Name.drop_front(strlen("__DARK_OBJC_FW_")).str() + ".framework/");
            } else if (Name.starts_with("__DARK_OBJC_HDR_")) {
                const MacroDirective *MD = Entry.second.getLatest();
                if (MD && MD->getKind() == MacroDirective::MD_Define) {
                    const MacroInfo *MI = MD->getMacroInfo();
                    if (MI && MI->getNumTokens() == 1) {
                        std::string S = PP.getSpelling(MI->getReplacementToken(0));
                        if (S.size() >= 2 && S.front() == '"' && S.back() == '"') {
                            WantedHeaders.push_back(S.substr(1, S.size() - 2));
                        }
                    }
                }
            }
        }
    }

    bool isWantedObjCSysLoc(SourceLocation Loc, const std::string &DeclName) const {
        if (Loc.isInvalid()) return false;
        if (!SM.isInSystemHeader(Loc)) return true;
        if (!DeclName.empty() && WantedObjC.count(DeclName)) return true;
        llvm::StringRef File = SM.getFilename(SM.getSpellingLoc(Loc));
        if (File.empty()) return false;
        for (const std::string &Hdr : WantedHeaders) {
            if (File.ends_with(Hdr)) return true;
        }
        for (const std::string &Fw : WantedFrameworks) {
            if (File.contains(Fw)) return true;
        }
        return false;
    }

    bool isWantedObjCContainer(SourceLocation Loc, const std::string &Name) const {
        if (Name.empty() || llvm::StringRef(Name).starts_with("_")) return false;
        if (Loc.isInvalid()) return false;
        if (!SM.isInSystemHeader(Loc)) return true;
        if (WantedObjC.count(Name)) return true;
        if (WantedObjC.empty()) {
            llvm::StringRef File = SM.getFilename(SM.getSpellingLoc(Loc));
            for (const std::string &Hdr : WantedHeaders) {
                if (File.ends_with(Hdr)) return true;
            }
        }
        return false;
    }

    static bool isNothrowFn(const FunctionDecl *FD) {
        if (!FD) return false;
        if (const auto *FPT = FD->getType()->getAs<FunctionProtoType>()) {
            return FPT->isNothrow();
        }
        return false;
    }

    static bool isSkippedNamespace(const NamespaceDecl *NS) {
        if (!NS || NS->isAnonymousNamespace()) return true;
        if (NS->isInline()) return false;
        llvm::StringRef Name = NS->getName();
        if (Name.empty() || Name.starts_with("_") || Name == "std" || Name == "swift") {
            return true;
        }
        return false;
    }

    static std::string namespacePathOf(const Decl *D) {
        std::vector<std::string> Parts;
        const DeclContext *DC = D->getDeclContext();
        while (DC) {
            if (const auto *NS = dyn_cast<NamespaceDecl>(DC)) {
                if (!NS->isInline() && !NS->isAnonymousNamespace() && !NS->getName().empty()) {
                    Parts.push_back(NS->getName().str());
                }
            }
            DC = DC->getParent();
        }
        std::string Out;
        for (auto It = Parts.rbegin(); It != Parts.rend(); ++It) {
            if (!Out.empty()) Out += "::";
            Out += *It;
        }
        return Out;
    }

    static std::string qualJoin(const std::string &Ns, const std::string &Name) {
        if (Ns.empty()) return Name;
        return Ns + "::" + Name;
    }

    /// Unique key used inside Dark's JSON record/enum tables (namespace-qualified in C++ unless user-aliased).
    std::string resolveTagName(const TagDecl *TD) {
        if (!TD) return "";
        const TagDecl *Canon = TD->getCanonicalDecl();
        auto It = TagNames.find(Canon);
        if (It != TagNames.end()) {
            return It->second;
        }
        if (!Canon->getName().empty()) {
            if (IsCpp) {
                std::string Ns = namespacePathOf(Canon);
                return qualJoin(Ns, Canon->getName().str());
            }
            return Canon->getName().str();
        }
        std::string Gen = "__anon_" + std::to_string(AnonCounter++);
        TagNames[Canon] = Gen;
        return Gen;
    }

    std::string cppSpellingOfTag(const TagDecl *TD) {
        const TagDecl *Canon = TD->getCanonicalDecl();
        auto It = AliasCppNames.find(Canon);
        if (It != AliasCppNames.end()) {
            return It->second;
        }
        std::string Name = Canon->getName().str();
        if (Name.empty()) {
            return resolveTagName(Canon);
        }
        std::string Ns = namespacePathOf(Canon);
        return qualJoin(Ns, Name);
    }

    void collectTypedefTagNames(const DeclContext *DC) {
        for (const Decl *D : DC->decls()) {
            if (const auto *LS = dyn_cast<LinkageSpecDecl>(D)) {
                collectTypedefTagNames(LS);
                continue;
            }
            if (const auto *NS = dyn_cast<NamespaceDecl>(D)) {
                if (!isSkippedNamespace(NS)) {
                    collectTypedefTagNames(NS);
                }
                continue;
            }
            if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                if (TD->isImplicit() || TD->getName().empty()) continue;
                QualType Underlying = TD->getUnderlyingType();
                if (const auto *TT = Underlying->getAs<TagType>()) {
                    const TagDecl *Tag = TT->getDecl()->getCanonicalDecl();
                    bool IsTemplateSpec = isa<ClassTemplateSpecializationDecl>(Tag);
                    if (Tag->getName().empty() || IsTemplateSpec) {
                        std::string Ns = IsCpp ? namespacePathOf(TD) : "";
                        std::string Alias = TD->getName().str();
                        std::string Key = qualJoin(Ns, Alias);
                        if (TagNames.find(Tag) == TagNames.end()) {
                            TagNames[Tag] = Key;
                            AliasCppNames[Tag] = Key;
                        }
                    }
                }
            }
        }
    }

    std::string linkSymbolOf(const FunctionDecl *FD) {
        if (const auto *Asm = FD->getAttr<AsmLabelAttr>()) {
            llvm::StringRef L = Asm->getLabel();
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
        if (FD->isExternC() || !IsCpp) {
            return FD->getNameAsString();
        }
        if (Mangle && Mangle->shouldMangleDeclName(FD)) {
            std::string Out;
            llvm::raw_string_ostream OS(Out);
            Mangle->mangleName(FD, OS);
            OS.flush();
            llvm::StringRef L(Out);
            if (L.starts_with("\x01")) {
                L = L.drop_front(1);
            }
#if defined(__APPLE__)
            // Darwin Mach-O prepends a single '_' to Itanium mangled symbols (`__Z...`);
            // `dlsym` expects the un-prefixed `_Z...` symbol name.
            if (L.starts_with("__Z")) {
                L = L.drop_front(1);
            }
#endif
            return L.str();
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
                bool IsLong = BT->getKind() == BuiltinType::Long || BT->getKind() == BuiltinType::ULong;
                J.object([&] {
                    J.attribute("kind", "int");
                    J.attribute("bits", static_cast<int64_t>(Bits));
                    J.attribute("signed", Signed);
                    if (IsChar) J.attribute("is_char", true);
                    if (IsLong) J.attribute("is_long", true);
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
        if (IsObjC) {
            if (const auto *OPT = dyn_cast<ObjCObjectPointerType>(Desugared.getTypePtr())) {
                if (OPT->isObjCClassType() || OPT->isObjCQualifiedClassType()) {
                    J.object([&] { J.attribute("kind", "objc_class"); });
                    return;
                }
                if (const ObjCInterfaceDecl *IFace = OPT->getInterfaceDecl()) {
                    J.object([&] {
                        J.attribute("kind", "objc_object");
                        J.attribute("name", IFace->getNameAsString());
                        J.attribute("is_protocol", false);
                    });
                    return;
                }
                if (OPT->getNumProtocols() > 0) {
                    const ObjCProtocolDecl *Proto = *OPT->qual_begin();
                    J.object([&] {
                        J.attribute("kind", "objc_object");
                        J.attribute("name", Proto->getNameAsString());
                        J.attribute("is_protocol", true);
                    });
                    return;
                }
                J.object([&] { J.attribute("kind", "objc_id"); });
                return;
            }
            if (const auto *BPT = dyn_cast<BlockPointerType>(Desugared.getTypePtr())) {
                QualType Pointee = BPT->getPointeeType().getCanonicalType();
                if (const auto *FPT = dyn_cast<FunctionProtoType>(Pointee.getTypePtr())) {
                    if (!FPT->isVariadic()) {
                        J.object([&] {
                            J.attribute("kind", "objc_block");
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
                }
                J.object([&] {
                    J.attribute("kind", "objc_block");
                    J.attribute("unsupported", true);
                    J.attributeBegin("ret");
                    J.object([&] { J.attribute("kind", "void"); });
                    J.attributeEnd();
                    J.attributeArray("params", [&] {});
                });
                return;
            }
            if (Desugared == Ctx.getObjCSelType().getCanonicalType()) {
                J.object([&] { J.attribute("kind", "objc_sel"); });
                return;
            }
        }
        if (const auto *RefT = dyn_cast<ReferenceType>(Desugared.getTypePtr())) {
            QualType Pointee = RefT->getPointeeType();
            QualType CanonPointee = Pointee.getCanonicalType();
            J.object([&] {
                J.attribute("kind", "ref");
                J.attribute("is_const", Pointee.isConstQualified());
                J.attribute("is_rvalue", isa<RValueReferenceType>(RefT));
                J.attributeBegin("pointee");
                writeTypeBody(J, CanonPointee, Pointee.isConstQualified());
                J.attributeEnd();
            });
            return;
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

    void collectPublicMethods(
        const CXXRecordDecl *CXX,
        std::vector<const CXXMethodDecl *> &Out,
        std::unordered_set<std::string> &SeenSig
    ) {
        if (!CXX || !CXX->hasDefinition()) return;
        for (const CXXMethodDecl *M : CXX->methods()) {
            if (!M || M->isDeleted() || M->isImplicit() || M->isUnavailable()) continue;
            if (isa<CXXConstructorDecl>(M) || isa<CXXDestructorDecl>(M) || isa<CXXConversionDecl>(M)) continue;
            if (M->isOverloadedOperator()) continue;
            if (M->getAccess() != AS_public) continue;
            if (M->isDependentContext() || M->getDescribedFunctionTemplate()) continue;
            std::string MName = M->getNameAsString();
            if (MName.empty() || llvm::StringRef(MName).starts_with("_")) continue;
            // Deduplicate overrides by name + param count + canonical param types
            std::string SigKey = MName + "#" + std::to_string(M->param_size()) + "#" + (M->isConst() ? "c" : "m");
            for (const ParmVarDecl *P : M->parameters()) {
                SigKey += "|";
                SigKey += P->getType().getCanonicalType().getAsString();
            }
            if (SeenSig.insert(SigKey).second) {
                Out.push_back(M);
            }
        }
        for (const CXXBaseSpecifier &Base : CXX->bases()) {
            if (Base.getAccessSpecifier() != AS_public) continue;
            if (const CXXRecordDecl *BaseRD = Base.getType()->getAsCXXRecordDecl()) {
                collectPublicMethods(BaseRD->getDefinition(), Out, SeenSig);
            }
        }
    }

    void writeRecordDecl(llvm::json::OStream &J, const RecordDecl *RD) {
        if (!RD || RD->isDependentContext()) return;
        const RecordDecl *Def = RD->getDefinition();
        const RecordDecl *Target = Def ? Def : cast<RecordDecl>(RD->getCanonicalDecl());
        std::string FullName = resolveTagName(Target);
        if (FullName.empty() || !EmittedRecords.insert(FullName).second) {
            return;
        }

        // First recursively emit any nested anonymous record definitions inside fields.
        if (Def && !Def->isInvalidDecl() && !Def->isDependentType()) {
            for (const FieldDecl *FD : Def->fields()) {
                emitReferencedRecordTypes(J, FD->getType());
            }
        }

        const auto *CXX = dyn_cast_or_null<CXXRecordDecl>(Def);
        bool IsAliased = TagNames.find(Target->getCanonicalDecl()) != TagNames.end();
        bool InSys = SM.isInSystemHeader(Target->getLocation());
        std::string Ns;
        std::string BaseName = FullName;
        if (IsCpp) {
            auto Pos = FullName.rfind("::");
            if (Pos != std::string::npos) {
                Ns = FullName.substr(0, Pos);
                BaseName = FullName.substr(Pos + 2);
            }
        }
        std::string CppName = IsCpp ? cppSpellingOfTag(Target) : FullName;

        bool IsTriviallyCopyable = true;
        bool IsStandardLayout = true;
        bool IsPolymorphic = false;
        bool HasPublicFieldsOnly = true;
        bool HasDestructor = false;
        bool HasNonTrivialDestructor = false;
        bool IsAbstract = false;
        bool IsCppClass = false;

        if (CXX && IsCpp && !CXX->isInvalidDecl() && !CXX->isDependentType()) {
            IsTriviallyCopyable = CXX->isTriviallyCopyable();
            IsStandardLayout = CXX->isStandardLayout();
            IsPolymorphic = CXX->isPolymorphic();
            IsAbstract = CXX->isAbstract();
            HasPublicFieldsOnly = CXX->getNumBases() == 0;
            for (const FieldDecl *FD : CXX->fields()) {
                if (FD->getAccess() != AS_public) {
                    HasPublicFieldsOnly = false;
                    break;
                }
            }
            const CXXDestructorDecl *Dtor = CXX->getDestructor();
            HasDestructor = !Dtor || (!Dtor->isDeleted() && Dtor->getAccess() == AS_public);
            HasNonTrivialDestructor = CXX->hasNonTrivialDestructor();
            IsCppClass = !IsTriviallyCopyable || !IsStandardLayout || IsPolymorphic || !HasPublicFieldsOnly
                         || !CXX->methods().empty();
        }

        J.object([&] {
            J.attribute("name", FullName);
            if (!Ns.empty()) J.attribute("namespace", Ns);
            if (IsCpp) J.attribute("cpp_name", CppName);
            J.attribute("is_union", Target->isUnion());
            J.attribute("has_tag", !Target->getName().empty());
            J.attribute("is_complete", Def != nullptr);
            J.attribute("is_packed", Target->hasAttr<PackedAttr>());
            if (IsCpp) {
                J.attribute("is_cpp_class", IsCppClass);
                J.attribute("is_trivially_copyable", IsTriviallyCopyable);
                J.attribute("is_standard_layout", IsStandardLayout);
                J.attribute("is_polymorphic", IsPolymorphic);
                J.attribute("has_public_fields_only", HasPublicFieldsOnly);
                J.attribute("has_destructor", HasDestructor);
                J.attribute("has_non_trivial_destructor", HasNonTrivialDestructor);
                J.attribute("is_abstract", IsAbstract);
            }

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

            if (CXX && IsCpp && !CXX->isInvalidDecl() && !CXX->isDependentType() && (!InSys || IsAliased)) {
                // Public constructors (default + non-copy/move constructors)
                J.attributeArray("constructors", [&] {
                    if (!IsAbstract) {
                        bool EmittedDefault = false;
                        for (const CXXConstructorDecl *Ctor : CXX->ctors()) {
                            if (!Ctor || Ctor->isDeleted() || Ctor->isUnavailable() || Ctor->getAccess() != AS_public) continue;
                            if (Ctor->isCopyOrMoveConstructor()) continue;
                            if (Ctor->isDependentContext() || Ctor->getDescribedFunctionTemplate()) continue;
                            if (Ctor->param_empty()) {
                                if (EmittedDefault) continue;
                                EmittedDefault = true;
                            } else if (Ctor->isImplicit()) {
                                continue;
                            }
                            // For defaulted parameters, also expose the minimum-arg overload? Keep exact params here.
                            J.object([&] {
                                J.attribute("variadic", Ctor->isVariadic());
                                J.attribute("is_nothrow", isNothrowFn(Ctor));
                                J.attributeArray("params", [&] {
                                    unsigned PIdx = 0;
                                    for (const ParmVarDecl *PVD : Ctor->parameters()) {
                                        J.object([&] {
                                            std::string PName = PVD->getNameAsString();
                                            if (PName.empty()) PName = "arg" + std::to_string(PIdx);
                                            J.attribute("name", PName);
                                            J.attributeBegin("type");
                                            writeTypeBody(
                                                J,
                                                PVD->getType().getCanonicalType(),
                                                PVD->getType().isConstQualified()
                                            );
                                            J.attributeEnd();
                                        });
                                        ++PIdx;
                                    }
                                });
                            });
                        }
                        if (!EmittedDefault && CXX->hasDefaultConstructor() && !CXX->hasUserDeclaredConstructor()) {
                            J.object([&] {
                                J.attribute("variadic", false);
                                J.attribute("is_nothrow", CXX->hasTrivialDefaultConstructor());
                                J.attributeArray("params", [&] {});
                            });
                        }
                    }
                });

                // Public methods (own + inherited public methods)
                std::vector<const CXXMethodDecl *> Methods;
                std::unordered_set<std::string> SeenSig;
                collectPublicMethods(CXX, Methods, SeenSig);
                J.attributeArray("methods", [&] {
                    for (const CXXMethodDecl *M : Methods) {
                        J.object([&] {
                            J.attribute("name", M->getNameAsString());
                            J.attribute("symbol", linkSymbolOf(M));
                            J.attribute("is_static", M->isStatic());
                            J.attribute("is_const", M->isConst());
                            J.attribute("is_virtual", M->isVirtual());
                            J.attribute("is_nothrow", isNothrowFn(M));
                            J.attribute("variadic", M->isVariadic());
                            J.attributeBegin("ret");
                            writeTypeBody(
                                J,
                                M->getReturnType().getCanonicalType(),
                                M->getReturnType().isConstQualified()
                            );
                            J.attributeEnd();
                            J.attributeArray("params", [&] {
                                unsigned PIdx = 0;
                                for (const ParmVarDecl *PVD : M->parameters()) {
                                    J.object([&] {
                                        std::string PName = PVD->getNameAsString();
                                        if (PName.empty()) PName = "arg" + std::to_string(PIdx);
                                        J.attribute("name", PName);
                                        J.attributeBegin("type");
                                        writeTypeBody(
                                            J,
                                            PVD->getType().getCanonicalType(),
                                            PVD->getType().isConstQualified()
                                        );
                                        J.attributeEnd();
                                    });
                                    ++PIdx;
                                }
                            });
                        });
                    }
                });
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
        if (!ED || ED->isDependentContext()) return;
        const EnumDecl *Def = ED->getDefinition();
        if (!Def) return;
        std::string FullName = resolveTagName(Def);
        if (!FullName.empty() && !EmittedEnums.insert(FullName).second) {
            return;
        }
        std::string Ns = IsCpp ? namespacePathOf(Def) : "";
        std::string CppName = IsCpp ? cppSpellingOfTag(Def) : FullName;
        QualType IntTy = Def->getIntegerType();
        uint64_t Bits = IntTy.isNull() ? 32 : Ctx.getTypeSize(IntTy);
        bool Signed = IntTy.isNull() ? true : IntTy->isSignedIntegerType();
        J.object([&] {
            J.attribute("name", FullName);
            if (!Ns.empty()) J.attribute("namespace", Ns);
            if (IsCpp) {
                J.attribute("cpp_name", CppName);
                J.attribute("is_scoped", Def->isScoped());
            }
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

    void walkRecords(llvm::json::OStream &J, const DeclContext *DC) {
        for (const Decl *D : DC->decls()) {
            if (const auto *LS = dyn_cast<LinkageSpecDecl>(D)) {
                walkRecords(J, LS);
            } else if (const auto *NS = dyn_cast<NamespaceDecl>(D)) {
                if (!isSkippedNamespace(NS)) walkRecords(J, NS);
            } else if (const auto *RD = dyn_cast<RecordDecl>(D)) {
                if (RD->isImplicit() || RD->isUnavailable() || RD->getLocation().isInvalid()) continue;
                if (IsCpp && SM.isInSystemHeader(RD->getLocation())) continue;
                if (IsObjC && !isWantedObjCSysLoc(RD->getLocation(), RD->getNameAsString())) continue;
                writeRecordDecl(J, RD);
            } else if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                if (TD->isImplicit() || TD->getLocation().isInvalid()) continue;
                if (IsCpp && SM.isInSystemHeader(TD->getLocation())) continue;
                if (IsObjC && !isWantedObjCSysLoc(TD->getLocation(), TD->getNameAsString())) continue;
                QualType U = TD->getUnderlyingType();
                if (const auto *RT = U->getAs<RecordType>()) {
                    writeRecordDecl(J, RT->getDecl());
                }
            }
        }
    }

    void walkEnums(llvm::json::OStream &J, const DeclContext *DC) {
        for (const Decl *D : DC->decls()) {
            if (const auto *LS = dyn_cast<LinkageSpecDecl>(D)) {
                walkEnums(J, LS);
            } else if (const auto *NS = dyn_cast<NamespaceDecl>(D)) {
                if (!isSkippedNamespace(NS)) walkEnums(J, NS);
            } else if (const auto *ED = dyn_cast<EnumDecl>(D)) {
                if (IsCpp && SM.isInSystemHeader(ED->getLocation())) continue;
                if (IsObjC && !isWantedObjCSysLoc(ED->getLocation(), ED->getNameAsString())) continue;
                writeEnumDecl(J, ED);
            } else if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                if (IsCpp && SM.isInSystemHeader(TD->getLocation())) continue;
                if (IsObjC && !isWantedObjCSysLoc(TD->getLocation(), TD->getNameAsString())) continue;
                QualType U = TD->getUnderlyingType();
                if (const auto *ETy = U->getAs<EnumType>()) {
                    writeEnumDecl(J, ETy->getDecl());
                }
            }
        }
    }

    void walkTypedefs(
        llvm::json::OStream &J,
        const DeclContext *DC,
        std::unordered_set<std::string> &SeenTypedefs
    ) {
        for (const Decl *D : DC->decls()) {
            if (const auto *LS = dyn_cast<LinkageSpecDecl>(D)) {
                walkTypedefs(J, LS, SeenTypedefs);
            } else if (const auto *NS = dyn_cast<NamespaceDecl>(D)) {
                if (!isSkippedNamespace(NS)) walkTypedefs(J, NS, SeenTypedefs);
            } else if (const auto *TD = dyn_cast<TypedefNameDecl>(D)) {
                if (TD->isImplicit()) continue;
                if (IsCpp && SM.isInSystemHeader(TD->getLocation())) continue;
                if (IsObjC && !isWantedObjCSysLoc(TD->getLocation(), TD->getNameAsString())) continue;
                std::string BaseName = TD->getNameAsString();
                if (BaseName.empty() || llvm::StringRef(BaseName).starts_with("__")) continue;
                std::string Ns = IsCpp ? namespacePathOf(TD) : "";
                std::string FullName = qualJoin(Ns, BaseName);
                if (!SeenTypedefs.insert(FullName).second) continue;

                QualType Canon = TD->getUnderlyingType().getCanonicalType();
                if (const auto *RT = dyn_cast<RecordType>(Canon.getTypePtr())) {
                    if (resolveTagName(RT->getDecl()) == FullName) continue;
                }
                if (const auto *ET = dyn_cast<EnumType>(Canon.getTypePtr())) {
                    if (resolveTagName(ET->getDecl()) == FullName) continue;
                }
                J.object([&] {
                    J.attribute("name", FullName);
                    if (!Ns.empty()) J.attribute("namespace", Ns);
                    J.attributeBegin("type");
                    writeTypeBody(J, Canon, TD->getUnderlyingType().isConstQualified());
                    J.attributeEnd();
                });
            }
        }
    }

    void walkFunctions(
        llvm::json::OStream &J,
        const DeclContext *DC,
        std::unordered_set<std::string> &SeenFns
    ) {
        for (const Decl *D : DC->decls()) {
            if (const auto *LS = dyn_cast<LinkageSpecDecl>(D)) {
                walkFunctions(J, LS, SeenFns);
            } else if (const auto *NS = dyn_cast<NamespaceDecl>(D)) {
                if (!isSkippedNamespace(NS)) walkFunctions(J, NS, SeenFns);
            } else if (const auto *FD = dyn_cast<FunctionDecl>(D)) {
                if (isa<CXXMethodDecl>(FD)) continue;
                if (FD->isImplicit() || FD->isDeleted() || FD->isUnavailable()) continue;
                if (FD->isOverloadedOperator() || FD->isDependentContext() || FD->getDescribedFunctionTemplate()) {
                    continue;
                }
                if (IsCpp && SM.isInSystemHeader(FD->getLocation())) continue;
                if (IsObjC && !isWantedObjCSysLoc(FD->getLocation(), FD->getNameAsString())) continue;
                const FunctionDecl *Def = nullptr;
                bool HasBody = FD->hasBody(Def);
                const FunctionDecl *Use = Def ? Def : FD;
                if (IsObjC && (Use->isUnavailable() || Use->getAvailability() == AR_Unavailable)) continue;
                std::string BaseName = Use->getNameAsString();
                if (BaseName.empty() || llvm::StringRef(BaseName).starts_with("__builtin_")) continue;
                std::string Ns = IsCpp ? namespacePathOf(Use) : "";
                std::string FullName = qualJoin(Ns, BaseName);
                std::string Sym = linkSymbolOf(Use);
                // In C++, preserve function overloads by keying on qualified name + mangled symbol!
                std::string DedupeKey = IsCpp ? (FullName + "#" + Sym) : FullName;
                if (!SeenFns.insert(DedupeKey).second) continue;

                bool IsStatic = Use->getStorageClass() == SC_Static;
                bool IsInline = Use->isInlined() || HasBody;
                bool InSys = SM.isInSystemHeader(Use->getLocation());
                if (IsStatic && !IsInline) continue;

                J.object([&] {
                    J.attribute("name", FullName);
                    if (!Ns.empty()) J.attribute("namespace", Ns);
                    if (IsCpp) {
                        J.attribute("cpp_name", FullName);
                        J.attribute("is_extern_c", Use->isExternC());
                        J.attribute("is_nothrow", isNothrowFn(Use));
                    }
                    if (IsObjC) {
                        J.attribute("ret_nonnull", isTypeNonNull(Use->getReturnType()));
                    }
                    J.attribute("symbol", Sym);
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
                                writeTypeBody(
                                    J,
                                    PVD->getType().getCanonicalType(),
                                    PVD->getType().isConstQualified()
                                );
                                J.attributeEnd();
                            });
                            ++PIdx;
                        }
                    });
                });
            }
        }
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
            if ((IsCpp || IsObjC) && SM.isInSystemHeader(Loc)) continue;
            if (MI->getNumTokens() == 0) continue;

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

    static bool isTypeNonNull(QualType QT) {
        if (auto NK = QT->getNullability()) {
            return *NK == NullabilityKind::NonNull;
        }
        return false;
    }

    void collectObjCProtocolMethods(
        const ObjCProtocolDecl *Proto,
        std::vector<const ObjCMethodDecl *> &Out,
        std::unordered_set<std::string> &SeenSel,
        std::unordered_set<const ObjCProtocolDecl *> &Visited
    ) {
        if (!Proto) return;
        const ObjCProtocolDecl *Def = Proto->getDefinition();
        if (!Def || !Visited.insert(Def).second) return;
        for (const ObjCMethodDecl *M : Def->methods()) {
            if (!M) continue;
            std::string Sel = M->getSelector().getAsString();
            if (Sel.empty() || llvm::StringRef(Sel).starts_with("_")) continue;
            std::string Key = std::string(M->isClassMethod() ? "+" : "-") + Sel;
            if (M->isUnavailable() || M->getAvailability() == AR_Unavailable) {
                SeenSel.insert(Key);
                continue;
            }
            if (M->isVariadic()) continue;
            if (SeenSel.insert(Key).second) {
                Out.push_back(M);
            }
        }
        for (const ObjCProtocolDecl *Parent : Def->protocols()) {
            collectObjCProtocolMethods(Parent, Out, SeenSel, Visited);
        }
    }

    void collectObjCInterfaceMethods(
        const ObjCInterfaceDecl *IFD,
        std::vector<const ObjCMethodDecl *> &Out,
        std::unordered_set<std::string> &SeenSel,
        std::unordered_set<const ObjCProtocolDecl *> &VisitedProtos
    ) {
        if (!IFD) return;
        const ObjCInterfaceDecl *Def = IFD->getDefinition();
        if (!Def) return;
        auto addMethod = [&](const ObjCMethodDecl *M) {
            if (!M) return;
            std::string Sel = M->getSelector().getAsString();
            if (Sel.empty() || llvm::StringRef(Sel).starts_with("_")) return;
            std::string Key = std::string(M->isClassMethod() ? "+" : "-") + Sel;
            if (M->isUnavailable() || M->getAvailability() == AR_Unavailable) {
                // Record unavailable overrides so superclass declarations of the same selector are suppressed!
                SeenSel.insert(Key);
                return;
            }
            if (M->isVariadic()) return;
            if (SeenSel.insert(Key).second) {
                Out.push_back(M);
            }
        };
        for (const ObjCMethodDecl *M : Def->methods()) {
            addMethod(M);
        }
        for (const ObjCCategoryDecl *Cat : Def->visible_categories()) {
            for (const ObjCMethodDecl *M : Cat->methods()) {
                addMethod(M);
            }
        }
        for (const ObjCProtocolDecl *P : Def->all_referenced_protocols()) {
            collectObjCProtocolMethods(P, Out, SeenSel, VisitedProtos);
        }
        if (const ObjCInterfaceDecl *Super = Def->getSuperClass()) {
            collectObjCInterfaceMethods(Super, Out, SeenSel, VisitedProtos);
        }
    }

    void writeObjCMethod(llvm::json::OStream &J, const ObjCMethodDecl *M) {
        J.object([&] {
            J.attribute("selector", M->getSelector().getAsString());
            J.attribute("is_class_method", M->isClassMethod());
            J.attribute("is_instancetype", M->hasRelatedResultType());
            J.attribute("is_property_accessor", M->isPropertyAccessor());
            J.attribute("ret_nonnull", isTypeNonNull(M->getReturnType()));
            J.attributeBegin("ret");
            writeTypeBody(J, M->getReturnType().getCanonicalType(), M->getReturnType().isConstQualified());
            J.attributeEnd();
            J.attributeArray("params", [&] {
                unsigned PIdx = 0;
                for (const ParmVarDecl *PVD : M->parameters()) {
                    J.object([&] {
                        std::string PName = PVD->getNameAsString();
                        if (PName.empty()) PName = "arg" + std::to_string(PIdx);
                        J.attribute("name", PName);
                        J.attribute("nonnull", isTypeNonNull(PVD->getType()));
                        J.attributeBegin("type");
                        writeTypeBody(J, PVD->getType().getCanonicalType(), PVD->getType().isConstQualified());
                        J.attributeEnd();
                    });
                    ++PIdx;
                }
            });
        });
    }

    void walkObjCClasses(llvm::json::OStream &J, const TranslationUnitDecl *TU) {
        if (!IsObjC) return;
        std::unordered_set<std::string> Emitted;
        for (const Decl *D : TU->decls()) {
            const auto *IFD = dyn_cast<ObjCInterfaceDecl>(D);
            if (!IFD) continue;
            const ObjCInterfaceDecl *Def = IFD->getDefinition();
            if (!Def) continue;
            std::string Name = Def->getNameAsString();
            if (!isWantedObjCContainer(Def->getLocation(), Name)) continue;
            if (!Emitted.insert(Name).second) continue;

            std::vector<const ObjCMethodDecl *> Methods;
            std::unordered_set<std::string> SeenSel;
            std::unordered_set<const ObjCProtocolDecl *> VisitedProtos;
            collectObjCInterfaceMethods(Def, Methods, SeenSel, VisitedProtos);

            J.object([&] {
                J.attribute("name", Name);
                if (const ObjCInterfaceDecl *Super = Def->getSuperClass()) {
                    J.attribute("superclass", Super->getNameAsString());
                }
                J.attributeArray("ancestors", [&] {
                    for (const ObjCInterfaceDecl *Anc = Def->getSuperClass(); Anc; Anc = Anc->getSuperClass()) {
                        J.value(Anc->getNameAsString());
                    }
                });
                J.attribute("is_protocol", false);
                J.attributeArray("methods", [&] {
                    for (const ObjCMethodDecl *M : Methods) {
                        writeObjCMethod(J, M);
                    }
                });
            });
        }
    }

    void walkObjCProtocols(llvm::json::OStream &J, const TranslationUnitDecl *TU) {
        if (!IsObjC) return;
        std::unordered_set<std::string> Emitted;
        for (const Decl *D : TU->decls()) {
            const auto *PD = dyn_cast<ObjCProtocolDecl>(D);
            if (!PD) continue;
            const ObjCProtocolDecl *Def = PD->getDefinition();
            if (!Def) continue;
            std::string Name = Def->getNameAsString();
            if (!isWantedObjCContainer(Def->getLocation(), Name)) continue;
            if (!Emitted.insert(Name).second) continue;

            std::vector<const ObjCMethodDecl *> Methods;
            std::unordered_set<std::string> SeenSel;
            std::unordered_set<const ObjCProtocolDecl *> VisitedProtos;
            collectObjCProtocolMethods(Def, Methods, SeenSel, VisitedProtos);

            J.object([&] {
                J.attribute("name", Name);
                J.attribute("is_protocol", true);
                J.attributeArray("methods", [&] {
                    for (const ObjCMethodDecl *M : Methods) {
                        writeObjCMethod(J, M);
                    }
                });
            });
        }
    }

    void extractAll(llvm::json::OStream &J) {
        const TranslationUnitDecl *TU = Ctx.getTranslationUnitDecl();
        collectObjCFilters();
        collectTypedefTagNames(TU);

        J.object([&] {
            J.attribute("pointer_bits", static_cast<int64_t>(Ctx.getTypeSize(Ctx.VoidPtrTy)));

            J.attributeArray("records", [&] { walkRecords(J, TU); });
            J.attributeArray("enums", [&] { walkEnums(J, TU); });
            J.attributeArray("typedefs", [&] {
                std::unordered_set<std::string> SeenTypedefs;
                walkTypedefs(J, TU, SeenTypedefs);
            });
            J.attributeArray("functions", [&] {
                std::unordered_set<std::string> SeenFns;
                walkFunctions(J, TU, SeenFns);
            });
            J.attributeArray("macros", [&] { writeMacros(J); });
            if (IsObjC) {
                J.attributeArray("objc_classes", [&] { walkObjCClasses(J, TU); });
                J.attributeArray("objc_protocols", [&] { walkObjCProtocols(J, TU); });
            }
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
            Err = "clang failed to parse header";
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
