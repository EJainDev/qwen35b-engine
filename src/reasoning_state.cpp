#include "reasoning_state.hpp"
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <array>
#include <memory>
#include <stdexcept>

namespace qwen35b {
namespace {
using Byte = unsigned char;
constexpr int nonce_size = 12, tag_size = 16;
void success(int result) {
    if (result != 1) throw std::runtime_error("reasoning encryption failed");
}

const auto & key() {
    static const auto secret = [] {
        std::array<Byte,32> bytes;
        success(RAND_priv_bytes(bytes.data(),bytes.size()));
        return bytes;
    }();
    return secret;
}

auto cipher(Byte * nonce, bool encrypt) {
    std::unique_ptr<EVP_CIPHER_CTX,decltype(&EVP_CIPHER_CTX_free)> ctx(EVP_CIPHER_CTX_new(),EVP_CIPHER_CTX_free);
    if (!ctx) throw std::bad_alloc();
    success(EVP_CipherInit_ex(ctx.get(),EVP_aes_256_gcm(),nullptr,key().data(),nonce,encrypt));
    return ctx;
}
}

// Ephemeral, process-local state. The client can carry it across store=false turns.
std::string seal_reasoning(std::string_view plaintext) {
    std::string raw(nonce_size + plaintext.size() + tag_size,0);
    auto bytes = reinterpret_cast<Byte *>(raw.data());
    success(RAND_bytes(bytes,nonce_size));
    auto ctx = cipher(bytes,true);
    int size = 0, final = 0;
    success(EVP_EncryptUpdate(ctx.get(),bytes+nonce_size,&size,
                              reinterpret_cast<const Byte *>(plaintext.data()),plaintext.size()));
    success(EVP_EncryptFinal_ex(ctx.get(),bytes+nonce_size+size,&final));
    success(EVP_CIPHER_CTX_ctrl(ctx.get(),EVP_CTRL_GCM_GET_TAG,tag_size,bytes+nonce_size+size+final));
    std::string encoded(4*((raw.size()+2)/3)+1,0);
    encoded.resize(EVP_EncodeBlock(reinterpret_cast<Byte *>(encoded.data()),bytes,raw.size()));
    return encoded;
}

std::string open_reasoning(std::string_view encoded) {
    const std::invalid_argument invalid("invalid or expired encrypted reasoning");
    if (encoded.size() < 40 || encoded.size()%4) throw invalid;
    std::string raw(encoded.size(),0);
    auto bytes = reinterpret_cast<Byte *>(raw.data());
    int n = EVP_DecodeBlock(bytes,reinterpret_cast<const Byte *>(encoded.data()),encoded.size());
    n -= int(encoded.ends_with('=')) + int(encoded.ends_with("=="));
    if (n < nonce_size+tag_size) throw invalid;
    auto ctx = cipher(bytes,false);
    success(EVP_CIPHER_CTX_ctrl(ctx.get(),EVP_CTRL_GCM_SET_TAG,tag_size,bytes+n-tag_size));
    std::string plaintext(n,0);
    auto out = reinterpret_cast<Byte *>(plaintext.data());
    int size = 0, final = 0;
    success(EVP_DecryptUpdate(ctx.get(),out,&size,bytes+nonce_size,n-nonce_size-tag_size));
    if (EVP_DecryptFinal_ex(ctx.get(),out+size,&final) != 1) throw invalid;
    plaintext.resize(size+final);
    return plaintext;
}
}
