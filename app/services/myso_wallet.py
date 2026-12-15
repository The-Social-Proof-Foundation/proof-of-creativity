"""
MySocial Wallet and Transaction Signing
Supports MySocial-specific derivation paths and transaction signing
"""
import base64
import os
import hashlib
import struct
from typing import Optional
import structlog
from eth_account import Account
from ecdsa import SigningKey, SECP256k1, NIST256p
from ecdsa.util import sigencode_string
from mnemonic import Mnemonic
from nacl.signing import SigningKey as Ed25519SigningKey
from nacl.encoding import RawEncoder

from app.services.myso_bip32 import mysocial_ed25519_path, slip10_ed25519_derive

logger = structlog.get_logger()

_BIP39 = Mnemonic("english")

# MySo SignatureScheme flags (myso-types `SignatureScheme::flag`).
_SCHEME_FLAGS = {"ed25519": 0x00, "secp256k1": 0x01, "secp256r1": 0x02, "mldsa65": 0x07}
_FLAG_SCHEMES = {flag: scheme for scheme, flag in _SCHEME_FLAGS.items()}

_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_MYSO_PRIVKEY_HRP = "mysoprivkey"


def _bech32_polymod(values) -> int:
    generator = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    chk = 1
    for value in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ value
        for i in range(5):
            chk ^= generator[i] if ((top >> i) & 1) else 0
    return chk


def _decode_mysoprivkey(value: str) -> bytes:
    """Decode a `mysoprivkey1...` string (BIP-173 Bech32) into `flag || privkey`."""
    value = value.strip().lower()
    sep = value.rfind("1")
    hrp, data_part = value[:sep], value[sep + 1:]
    if hrp != _MYSO_PRIVKEY_HRP or len(data_part) < 7:
        raise ValueError("not a mysoprivkey1... string")
    try:
        data = [_BECH32_CHARSET.index(c) for c in data_part]
    except ValueError as exc:
        raise ValueError("invalid Bech32 character in mysoprivkey") from exc
    hrp_expanded = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]
    if _bech32_polymod(hrp_expanded + data) != 1:
        raise ValueError("invalid mysoprivkey checksum")

    acc, bits, out = 0, 0, bytearray()
    for value5 in data[:-6]:
        acc = (acc << 5) | value5
        bits += 5
        if bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 0xFF)
    if bits >= 5 or (acc << (8 - bits)) & 0xFF:
        raise ValueError("invalid mysoprivkey padding")
    return bytes(out)

class MySocialWallet:
    """
    MySocial wallet with custom derivation paths
    - mldsa65: private-key only (32-byte FIPS 204 seed), no mnemonic path
    - ed25519: m/44'/6976'/{account}'/{change}'/{address}'
    - secp256k1: m/54'/6976'/{account}'/{change}/{address}
    - secp256r1: m/74'/6976'/{account}'/{change}/{address}
    """
    
    def __init__(self, mnemonic: Optional[str] = None, private_key: Optional[str] = None, curve: str = "ed25519"):
        """
        Initialize wallet from mnemonic or private key
        
        Args:
            mnemonic: BIP39 mnemonic phrase
            private_key: `mysoprivkey1...`, or hex/Base64 of `flag || privkey` or a bare 32-byte key
            curve: "ed25519", "secp256k1", "secp256r1" or "mldsa65". Ignored when the key carries
                a scheme flag, which always wins.
        """
        self.curve = curve
        self.private_key_hex = None
        self.address = None
        self._mldsa_keys: Optional[tuple[bytes, bytes]] = None

        if private_key:
            private_key = private_key.strip()
            hex_body = private_key[2:] if private_key.startswith("0x") else private_key
            if private_key.startswith(_MYSO_PRIVKEY_HRP):
                self._load_flagged_key(_decode_mysoprivkey(private_key))
            elif hex_body and all(c in "0123456789abcdefABCDEF" for c in hex_body):
                raw = bytes.fromhex(hex_body)
                if len(raw) == 33:
                    self._load_flagged_key(raw)
                else:
                    self.private_key_hex = "0x" + hex_body
            else:
                try:
                    decoded = base64.b64decode(private_key, validate=True)
                except Exception as e:
                    raise ValueError(f"Invalid private key format (expected mysoprivkey, hex or Base64): {e}")
                if len(decoded) == 33:
                    self._load_flagged_key(decoded)
                elif len(decoded) == 32:
                    self.private_key_hex = "0x" + decoded.hex()
                else:
                    raise ValueError(f"Unexpected key length: {len(decoded)} bytes")

            self._derive_address()
            logger.info("MySocial wallet initialized from private key", curve=self.curve)
            
        elif mnemonic:
            # Derive from mnemonic with MySocial path
            self._init_from_mnemonic(mnemonic, account=0, change=0, address_index=0)
            logger.info("MySocial wallet initialized from mnemonic", curve=curve)
            
        else:
            raise ValueError("Must provide either mnemonic or private_key")
    
    def _load_flagged_key(self, blob: bytes) -> None:
        """Load a keystore-style `flag || privkey` blob; the flag selects the scheme."""
        scheme = _FLAG_SCHEMES.get(blob[0])
        if scheme is None:
            raise ValueError(f"Unsupported key scheme flag: {blob[0]:#04x}")
        if scheme != self.curve:
            logger.info("Key scheme flag overrides configured curve", configured=self.curve, scheme=scheme)
        self.curve = scheme
        self.private_key_hex = "0x" + blob[1:].hex()

    def _mldsa65_keys(self) -> tuple[bytes, bytes]:
        """(public_key, expanded_signing_key) for the 32-byte FIPS 204 seed, expanded once."""
        if self._mldsa_keys is None:
            from dilithium_py.ml_dsa import ML_DSA_65

            seed = bytes.fromhex(self.private_key_hex.replace("0x", ""))
            if len(seed) != 32:
                raise ValueError(f"ML-DSA-65 private key must be the 32-byte seed, got {len(seed)} bytes")
            self._mldsa_keys = ML_DSA_65.key_derive(seed)
        return self._mldsa_keys

    def _init_from_mnemonic(self, mnemonic: str, account: int = 0, change: int = 0, address_index: int = 0):
        """Initialize wallet from mnemonic with MySocial derivation path"""
        if not _BIP39.check(mnemonic):
            raise ValueError("Invalid BIP39 mnemonic")

        seed = _BIP39.to_seed(mnemonic)

        if self.curve == "ed25519":
            path = mysocial_ed25519_path(account, change, address_index)
            private_key_bytes = slip10_ed25519_derive(seed, path)
            self.private_key_hex = "0x" + private_key_bytes.hex()
        elif self.curve in ("secp256k1", "secp256r1"):
            self.private_key_hex = self._derive_mnemonic_secp_via_bip_utils(
                seed, account, change, address_index
            )
        elif self.curve == "mldsa65":
            raise ValueError("Mnemonic derivation is not supported for mldsa65; set MYSO_ORACLE_PRIVATE_KEY")
        else:
            raise ValueError(f"Unsupported curve: {self.curve}")

        self._derive_address()

    def _derive_mnemonic_secp_via_bip_utils(
        self,
        seed: bytes,
        account: int,
        change: int,
        address_index: int,
    ) -> str:
        """
        secp256k1/r1 mnemonic paths still rely on bip-utils (optional extra).
        Oracle deployments should prefer MYSO_ORACLE_PRIVATE_KEY on Python 3.14+.
        """
        try:
            from bip_utils import Bip32Slip10Nist256p1, Bip32Slip10Secp256k1
        except ImportError as exc:
            raise ImportError(
                "Mnemonic derivation for secp256k1/secp256r1 requires bip-utils "
                "(Python 3.10–3.13). Set MYSO_ORACLE_PRIVATE_KEY instead, or install "
                "bip-utils in a Python 3.13 virtualenv."
            ) from exc

        if self.curve == "secp256k1":
            bip32_ctx = Bip32Slip10Secp256k1.FromSeed(seed)
            bip32_ctx = bip32_ctx.ChildKey(54 + 0x80000000)
            bip32_ctx = bip32_ctx.ChildKey(6976 + 0x80000000)
            bip32_ctx = bip32_ctx.ChildKey(account + 0x80000000)
            bip32_ctx = bip32_ctx.ChildKey(change)
            bip32_ctx = bip32_ctx.ChildKey(address_index)
        else:
            bip32_ctx = Bip32Slip10Nist256p1.FromSeed(seed)
            bip32_ctx = bip32_ctx.ChildKey(74 + 0x80000000)
            bip32_ctx = bip32_ctx.ChildKey(6976 + 0x80000000)
            bip32_ctx = bip32_ctx.ChildKey(account + 0x80000000)
            bip32_ctx = bip32_ctx.ChildKey(change)
            bip32_ctx = bip32_ctx.ChildKey(address_index)

        return bip32_ctx.PrivateKey().Raw().ToHex()
    
    def _derive_address(self):
        """Derive MySocial address from private key using BLAKE2b-256"""
        if self.curve == "ed25519":
            # Get public key from Ed25519 private key
            private_key_bytes = bytes.fromhex(self.private_key_hex.replace("0x", ""))
            signing_key = Ed25519SigningKey(private_key_bytes)
            verify_key = signing_key.verify_key
            pub_key_bytes = bytes(verify_key)  # 32 bytes
            
            # MySocial address: BLAKE2b(0x00 || pub_key_bytes)
            flag_and_pubkey = bytes([0x00]) + pub_key_bytes  # 0x00 = Ed25519 flag
            address_bytes = hashlib.blake2b(flag_and_pubkey, digest_size=32).digest()
            self.address = "0x" + address_bytes.hex()
            
        elif self.curve == "secp256k1":
            # Get public key using eth_account
            account = Account.from_key(self.private_key_hex)
            # Get uncompressed public key (65 bytes: 0x04 + 32-byte x + 32-byte y)
            pub_key_bytes = account._key_obj.public_key.to_bytes()
            
            # MySocial address: BLAKE2b(0x01 || pub_key_bytes)
            flag_and_pubkey = bytes([0x01]) + pub_key_bytes  # 0x01 = secp256k1 flag
            address_bytes = hashlib.blake2b(flag_and_pubkey, digest_size=32).digest()
            self.address = "0x" + address_bytes.hex()
            
        elif self.curve == "secp256r1":
            # Get public key using ecdsa library
            private_key_bytes = bytes.fromhex(self.private_key_hex.replace("0x", ""))
            signing_key = SigningKey.from_string(private_key_bytes, curve=NIST256p)
            verifying_key = signing_key.get_verifying_key()
            
            # Get uncompressed public key (64 bytes: 32-byte x + 32-byte y)
            pub_key_bytes = b'\x04' + verifying_key.to_string()  # Add 0x04 prefix
            
            # MySocial address: BLAKE2b(0x02 || pub_key_bytes)
            flag_and_pubkey = bytes([0x02]) + pub_key_bytes  # 0x02 = secp256r1 flag
            address_bytes = hashlib.blake2b(flag_and_pubkey, digest_size=32).digest()
            self.address = "0x" + address_bytes.hex()

        elif self.curve == "mldsa65":
            pub_key_bytes, _ = self._mldsa65_keys()
            address_bytes = hashlib.blake2b(bytes([0x07]) + pub_key_bytes, digest_size=32).digest()
            self.address = "0x" + address_bytes.hex()

        else:
            raise ValueError(f"Unsupported curve: {self.curve}")
    
    def sign_transaction(self, message: bytes) -> str:
        """
        Sign a transaction message
        
        Args:
            message: Transaction data to sign
            
        Returns:
            Hex-encoded signature
        """
        if self.curve == "ed25519":
            return self._sign_ed25519(message)
        elif self.curve == "secp256k1":
            return self._sign_secp256k1(message)
        elif self.curve == "secp256r1":
            return self._sign_secp256r1(message)
        elif self.curve == "mldsa65":
            return self._sign_mldsa65(message)
        else:
            raise ValueError(f"Unsupported curve: {self.curve}")

    def sign_transaction_block_b64(self, tx_bytes_b64: str) -> str:
        """
        Sign BCS-serialized transaction bytes for myso_executeTransactionBlock.

        Returns a base64-encoded user signature: flag || signature || public_key.
        """
        intent = bytes([0, 0, 0])
        message = intent + base64.b64decode(tx_bytes_b64)
        signature_hex = self.sign_transaction(message)
        signature_bytes = bytes.fromhex(signature_hex)
        flag = _SCHEME_FLAGS[self.curve]
        public_key_bytes = bytes.fromhex(self.get_public_key())
        return base64.b64encode(bytes([flag]) + signature_bytes + public_key_bytes).decode()
    
    def _sign_ed25519(self, message: bytes) -> str:
        """Sign with Ed25519"""
        private_key_bytes = bytes.fromhex(self.private_key_hex.replace("0x", ""))
        signing_key = Ed25519SigningKey(private_key_bytes)
        
        # Hash message with BLAKE2b
        message_hash = hashlib.blake2b(message, digest_size=32).digest()
        
        # Sign
        signature = signing_key.sign(message_hash, encoder=RawEncoder)
        return signature.signature.hex()
    
    def _sign_secp256k1(self, message: bytes) -> str:
        """Sign with secp256k1 (Ethereum-compatible)"""
        account = Account.from_key(self.private_key_hex)
        
        # Hash message (MySocial transaction format)
        message_hash = hashlib.blake2b(message, digest_size=32).digest()
        
        # Sign
        signed_message = account.signHash(message_hash)
        
        # Return signature (r, s, v format)
        signature = signed_message.signature.hex()
        return signature
    
    def _sign_secp256r1(self, message: bytes) -> str:
        """Sign with secp256r1 (P-256)"""
        private_key_bytes = bytes.fromhex(self.private_key_hex.replace("0x", ""))
        signing_key = SigningKey.from_string(private_key_bytes, curve=NIST256p)
        
        # Hash message
        message_hash = hashlib.blake2b(message, digest_size=32).digest()
        
        # Sign
        signature = signing_key.sign_digest(message_hash, sigencode=sigencode_string)
        return signature.hex()
    
    def _sign_mldsa65(self, message: bytes) -> str:
        """Sign with ML-DSA-65 (FIPS 204), matching fastcrypto-pq: hedged, empty context."""
        from dilithium_py.ml_dsa import ML_DSA_65

        _, signing_key = self._mldsa65_keys()
        message_hash = hashlib.blake2b(message, digest_size=32).digest()
        return ML_DSA_65.sign(signing_key, message_hash, ctx=b"").hex()

    def get_address(self) -> str:
        """Get wallet address"""
        return self.address
    
    def get_public_key(self) -> str:
        """Get public key in hex format"""
        if self.curve == "ed25519":
            private_key_bytes = bytes.fromhex(self.private_key_hex.replace("0x", ""))
            signing_key = Ed25519SigningKey(private_key_bytes)
            verify_key = signing_key.verify_key
            return bytes(verify_key).hex()
        
        elif self.curve == "secp256k1":
            account = Account.from_key(self.private_key_hex)
            # Get uncompressed public key
            return account._key_obj.public_key.to_hex()
        
        elif self.curve == "secp256r1":
            private_key_bytes = bytes.fromhex(self.private_key_hex.replace("0x", ""))
            signing_key = SigningKey.from_string(private_key_bytes, curve=NIST256p)
            verifying_key = signing_key.get_verifying_key()
            return verifying_key.to_string().hex()

        elif self.curve == "mldsa65":
            return self._mldsa65_keys()[0].hex()

        raise ValueError(f"Unsupported curve: {self.curve}")
    
    @staticmethod
    def generate_mnemonic() -> str:
        """Generate a new BIP39 mnemonic (24 words)."""
        return _BIP39.generate(strength=256)


def load_oracle_wallet() -> MySocialWallet:
    """
    Load oracle wallet from environment variables
    
    Environment variables:
    - MYSO_ORACLE_PRIVATE_KEY: mysoprivkey1..., or Base64/hex of flag || privkey. The flag picks
      the scheme, so an ML-DSA-65 keystore export needs no MYSO_ORACLE_CURVE.
    - MYSO_ORACLE_MNEMONIC: BIP39 mnemonic (not for mldsa65)
    - MYSO_ORACLE_CURVE: scheme for flagless keys: "ed25519", "secp256k1", "secp256r1" or
      "mldsa65" (default: ed25519)
    """
    private_key = os.getenv("MYSO_ORACLE_PRIVATE_KEY")
    mnemonic = os.getenv("MYSO_ORACLE_MNEMONIC")
    curve = os.getenv("MYSO_ORACLE_CURVE", "ed25519")  # Default to Ed25519
    
    if not private_key and not mnemonic:
        raise ValueError("Must set MYSO_ORACLE_PRIVATE_KEY or MYSO_ORACLE_MNEMONIC")
    
    if private_key:
        wallet = MySocialWallet(private_key=private_key, curve=curve)
    else:
        wallet = MySocialWallet(mnemonic=mnemonic, curve=curve)
    
    logger.info("Oracle wallet loaded",
               address=wallet.get_address(),
               curve=wallet.curve)
    
    return wallet

