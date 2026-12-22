# `std.crypto` — Cross-Platform Cryptographic Standard Library

`std.crypto` provides a comprehensive suite of modern cryptographic primitives backed by each platform's native OS crypto library, with pure-Dark fallbacks so every algorithm works seamlessly across **macOS**, **iOS**, **Windows**, **Linux**, **Android**, **BSD**, and **WASM / WASI / Freestanding**.

## Platform Backends

| Target | OS Crypto Backend |
| :--- | :--- |
| **macOS / iOS** | Apple `CommonCrypto` (`CC_SHA1/256/384/512`, `CCHmac`, `CCKeyDerivationPBKDF`, `CCCrypt` hardware AES — built into `libSystem`) |
| **Windows** | Windows CNG (`bcrypt.dll`: `BCryptCreateHash`, `BCryptEncrypt`/`Decrypt`, `BCryptDeriveKeyPBKDF2`) |
| **Linux / Android / BSD** | OpenSSL / BoringSSL (`libcrypto`: `EVP_Digest`, `HMAC`, `PKCS5_PBKDF2_HMAC`, `EVP_aes_256_*`) |
| **WASM / WASI / Freestanding** | Pure-Dark FIPS 180-4 / RFC 2104 / RFC 2898 / RFC 7693 / RFC 8439 / RFC 7748 |

## Algorithms & Submodules

- **Digests (`std.crypto.digest`)**:
  - One-shot & streaming: `sha1`/`Sha1`, `sha256`/`Sha256`, `sha384`/`Sha384`, `sha512`/`Sha512`
  - `blake2b(data, key, outLen)`, `blake2b256`, `blake2b512` (RFC 7693)
- **MACs & KDFs (`std.crypto.digest`)**:
  - `hmacSha1`, `hmacSha256`, `hmacSha384`, `hmacSha512`
  - `pbkdf2Sha256`, `pbkdf2Sha512` (RFC 2898)
  - `hkdfExtractSha256`, `hkdfExpandSha256`, `hkdfSha256` (RFC 5869)
- **Symmetric & AEAD Ciphers (`std.crypto.cipher`)**:
  - `aes256GcmEncrypt`, `aes256GcmDecrypt` (NIST SP 800-38D AEAD, 32-byte key, 12-byte nonce, AAD, 16-byte tag)
  - `aes256CbcEncrypt`, `aes256CbcDecrypt` (PKCS#7 padding)
  - `chacha20Poly1305Encrypt`, `chacha20Poly1305Decrypt` (RFC 8439 constant-time AEAD, works on all targets incl. WASM)
- **Elliptic-Curve Key Exchange (`std.crypto.ec`)**:
  - `X25519Keypair.generate()`, `x25519(secret, peerPublic)`, `x25519PublicKey(secret)` (RFC 7748)
- **Randomness, Constant-Time & Encoding (`std.crypto.encoding`)**:
  - `randomBytes`, `constantTimeEq`, `toHex`, `fromHex`, `base64Encode`, `base64UrlEncode`, `base64Decode`

## Quick Example

```dark
use std.crypto.{
    X25519Keypair,
    aes256GcmDecrypt,
    aes256GcmEncrypt,
    chacha20Poly1305Decrypt,
    chacha20Poly1305Encrypt,
    hkdfSha256,
    sha256Str,
}

// Key agreement (X25519)
alice := X25519Keypair.generate()
bob := X25519Keypair.generate()
shared := alice.sharedSecret(bob.public)

// Authenticated encryption (ChaCha20-Poly1305 or AES-256-GCM)
nonce := [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8]
sealed := chacha20Poly1305Encrypt(shared, nonce, "aad".asBytes(), "secret".asBytes())
plain := chacha20Poly1305Decrypt(shared, nonce, "aad".asBytes(), sealed.ciphertext.asSlice(), sealed.tag)
```
