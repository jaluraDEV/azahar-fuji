// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <optional>
#include <vector>
#include "common/file_util.h"
#include "common/logging/log.h"
#include "core/file_sys/certificate.h"
#include "core/file_sys/ncch_container.h"
#include "core/file_sys/signature.h"
#include "core/file_sys/ticket.h"
#include "core/file_sys/title_metadata.h"
#include "core/hle/service/am/trust_chain.h"
#include "core/hw/rsa/rsa.h"

namespace Service::AM {

namespace {

// Walk limit for certificates up to Root.
constexpr std::size_t MaxChainLength = 8;

bool IsValidCertificateName(const std::string& name) {
    if (name.empty() || name.size() > 0x80) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               c == '-' || c == '_';
    });
}

std::string GetCertificatePath(const std::string& full_name) {
    return GetCertsDirectory() + full_name + ".cert";
}

std::optional<FileSys::Certificate> LoadCertificate(const std::string& full_name) {
    if (!IsValidCertificateName(full_name)) {
        return std::nullopt;
    }
    FileUtil::IOFile file(GetCertificatePath(full_name), "rb");
    if (!file.IsOpen()) {
        return std::nullopt;
    }
    std::vector<u8> data(file.GetSize());
    if (file.ReadBytes(data.data(), data.size()) != data.size()) {
        return std::nullopt;
    }
    FileSys::Certificate certificate;
    if (certificate.Load(data) == 0 || certificate.GetFullName() != full_name) {
        return std::nullopt;
    }
    return certificate;
}

bool StoreCertificate(const FileSys::Certificate& certificate) {
    const std::string full_name = certificate.GetFullName();
    if (!IsValidCertificateName(full_name)) {
        return false;
    }
    FileUtil::CreateFullPath(GetCertsDirectory());
    const std::vector<u8> data = certificate.Serialize();
    FileUtil::IOFile file(GetCertificatePath(full_name), "wb");
    return file.IsOpen() && file.WriteBytes(data.data(), data.size()) == data.size();
}

std::optional<FileSys::Certificate> FindCertificate(
    const std::string& full_name, std::span<const FileSys::Certificate> pending = {}) {
    for (const auto& certificate : pending) {
        if (certificate.GetFullName() == full_name) {
            return certificate;
        }
    }
    return LoadCertificate(full_name);
}

bool IsIssuedByRoot(const FileSys::Certificate& certificate) {
    // Only CA certificates can be issued by Root.
    if (certificate.GetIssuerString() != "Root" || !certificate.GetNameString().starts_with("CA")) {
        return false;
    }
    HW::RSA::InitSlots();
    const auto& root = HW::RSA::GetEsRootSlot();
    if (!root) {
        LOG_ERROR(Service_AM, "The Root public key is missing");
        return false;
    }
    if (certificate.GetSignatureType() != FileSys::SignatureType::Rsa4096Sha256) {
        return false;
    }
    return root.Verify(certificate.GetSignedData(), certificate.GetSignature());
}

/// Verify a certificate up to Root.
bool VerifyCertificateChain(const FileSys::Certificate& certificate,
                            std::span<const FileSys::Certificate> pending) {
    FileSys::Certificate current = certificate;
    for (std::size_t depth = 0; depth < MaxChainLength; depth++) {
        if (current.GetIssuerString() == "Root") {
            return IsIssuedByRoot(current);
        }
        const auto issuer = FindCertificate(current.GetIssuerString(), pending);
        if (!issuer || !current.VerifyIssuedBy(*issuer)) {
            return false;
        }
        current = *issuer;
    }
    return false;
}

/// Verifies a signature made by the issuer certificate, which must be issued by a CA
/// certificate issued by Root, and whose name must start with one of the prefixes.
Result VerifyDataSignature(const std::string& issuer, std::span<const std::string_view> prefixes,
                           u32 signature_type, std::span<const u8> signature,
                           std::span<const u8> data) {
    const auto signer = FindCertificate(issuer);
    if (!signer) {
        LOG_ERROR(Service_AM, "Certificate {} not found", issuer);
        return ResultVerificationFailed;
    }
    const std::string name = signer->GetNameString();
    if (std::none_of(prefixes.begin(), prefixes.end(),
                     [&name](std::string_view prefix) { return name.starts_with(prefix); })) {
        LOG_ERROR(Service_AM, "Certificate {} cannot sign this object", issuer);
        return ResultVerificationFailed;
    }
    const auto ca = FindCertificate(signer->GetIssuerString());
    if (!ca || !IsIssuedByRoot(*ca) || !signer->VerifyIssuedBy(*ca)) {
        LOG_ERROR(Service_AM, "Certificate chain of {} is not valid", issuer);
        return ResultVerificationFailed;
    }
    if (!signer->VerifySignature(signature_type, signature, data)) {
        LOG_ERROR(Service_AM, "Signature by {} is not valid", issuer);
        return ResultVerificationFailed;
    }
    return ResultSuccess;
}

bool VerifyRsaSha256(const HW::RSA::RsaSlot& key, std::span<const u8> signature,
                     std::span<const u8> data) {
    return key && key.Verify(data, signature);
}

} // namespace

std::string GetCertsDirectory() {
    return fmt::format("{}/dbs/certs.db/", FileUtil::GetUserPath(FileUtil::UserPath::NANDDir));
}

void EnsureDefaultCertificates() {
    FileUtil::CreateFullPath(GetCertsDirectory());
}

Result ImportCertificates(std::span<const u8> data) {
    std::vector<FileSys::Certificate> certificates;
    std::size_t offset = 0;
    while (offset < data.size()) {
        FileSys::Certificate certificate;
        const std::size_t size = certificate.Load(data, offset);
        if (size == 0) {
            LOG_ERROR(Service_AM, "Invalid certificate at offset {:#x}", offset);
            return ResultVerificationFailed;
        }
        certificates.push_back(std::move(certificate));
        offset += size;
    }

    for (const auto& certificate : certificates) {
        if (!IsValidCertificateName(certificate.GetFullName()) ||
            !VerifyCertificateChain(certificate, certificates)) {
            LOG_ERROR(Service_AM, "Certificate {} does not verify", certificate.GetFullName());
            return ResultVerificationFailed;
        }
    }

    for (const auto& certificate : certificates) {
        if (!LoadCertificate(certificate.GetFullName()) && !StoreCertificate(certificate)) {
            LOG_ERROR(Service_AM, "Could not write certificate {}", certificate.GetFullName());
        }
    }
    return ResultSuccess;
}

Result VerifyTicket(const FileSys::Ticket& ticket) {
    if (ticket.GetSignatureType() != FileSys::SignatureType::Rsa2048Sha256) {
        return ResultInvalidSignatureType;
    }
    if (ticket.GetFormatVersion() != 1) {
        return ResultInvalidTicketVersion;
    }
    static constexpr std::array<std::string_view, 1> prefixes{"XS"};
    return VerifyDataSignature(ticket.GetIssuer(), prefixes, ticket.GetSignatureType(),
                               ticket.GetSignature(), ticket.GetSignedData());
}

Result VerifyTitleMetadata(const FileSys::TitleMetadata& tmd) {
    if (tmd.GetSignatureType() != FileSys::SignatureType::Rsa2048Sha256) {
        return ResultInvalidSignatureType;
    }
    if (tmd.GetFormatVersion() != 1) {
        return ResultInvalidTMDVersion;
    }
    static constexpr std::array<std::string_view, 2> prefixes{"CP", "SP"};
    const Result result = VerifyDataSignature(tmd.GetIssuer(), prefixes, tmd.GetSignatureType(),
                                              tmd.GetSignature(), tmd.GetSignedData());
    if (result.IsError()) {
        return result;
    }
    if (!tmd.VerifyContentInfoHashes()) {
        LOG_ERROR(Service_AM, "TMD content record hashes do not match");
        return ResultVerificationFailed;
    }
    return ResultSuccess;
}

Result VerifyNCCHSignature(const NCCH_Header& header, std::span<const u8> exheader) {
    if (header.magic != FileUtil::MakeMagic('N', 'C', 'C', 'H')) {
        return ResultInvalidNCCH;
    }
    const auto* raw_header = reinterpret_cast<const u8*>(&header);
    const std::span<const u8> signed_header{raw_header + sizeof(header.signature),
                                            sizeof(NCCH_Header) - sizeof(header.signature)};
    const std::span<const u8> header_signature{header.signature};

    HW::RSA::InitSlots();

    // CFAs are signed with a fixed key. A CXI header is signed with the key in the
    // access descriptor of its extended header, which is itself signed with a fixed key.
    if (header.is_data && !header.is_executable) {
        if (!VerifyRsaSha256(HW::RSA::GetNcchCfaSlot(), header_signature, signed_header)) {
            LOG_ERROR(Service_AM, "CFA header signature is not valid");
            return ResultInvalidNCCH;
        }
        return ResultSuccess;
    }

    if (exheader.size() < sizeof(ExHeader_Header)) {
        return ResultInvalidNCCH;
    }
    const auto* ex = reinterpret_cast<const ExHeader_Header*>(exheader.data());
    const auto* access_desc = reinterpret_cast<const u8*>(&ex->access_desc);
    const std::span<const u8> access_desc_signature{ex->access_desc.signature};
    const std::span<const u8> access_desc_signed{access_desc + sizeof(ex->access_desc.signature),
                                                 sizeof(ex->access_desc) -
                                                     sizeof(ex->access_desc.signature)};
    if (!VerifyRsaSha256(HW::RSA::GetAccessDescSlot(), access_desc_signature, access_desc_signed)) {
        LOG_ERROR(Service_AM, "Access descriptor signature is not valid");
        return ResultInvalidNCCH;
    }
    const HW::RSA::RsaSlot header_key(
        {0x01, 0x00, 0x01}, std::vector<u8>(std::begin(ex->access_desc.ncch_public_key_modulus),
                                            std::end(ex->access_desc.ncch_public_key_modulus)));
    if (!VerifyRsaSha256(header_key, header_signature, signed_header)) {
        LOG_ERROR(Service_AM, "CXI header signature is not valid");
        return ResultInvalidNCCH;
    }
    return ResultSuccess;
}

} // namespace Service::AM
