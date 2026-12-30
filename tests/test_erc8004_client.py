"""Offline tests for ERC8004Client.resolve_agent (no RPC, no keys)."""

import pytest
from eth_abi import decode, encode
from web3 import Web3
from web3.exceptions import ContractLogicError
from web3.providers.base import BaseProvider

from spoon_ai.identity.erc8004_abi import get_abi
from spoon_ai.identity.erc8004_client import ERC8004Client

OWNER = "0x183D02EC034EbdA7544bA3b30DbE29AdFDEc8E5A"
REGISTRY = "0x8004A169FB4a3325136EB29fA0ceB6D2e539a432"
URI = "https://example.com/agent-registration.json"


def selector(signature: str) -> str:
    return Web3.keccak(text=signature)[:4].hex().removeprefix("0x")


OWNER_OF = selector("ownerOf(uint256)")
TOKEN_URI = selector("tokenURI(uint256)")
GET_METADATA = selector("getMetadata(uint256,string)")


class FakeRegistry(BaseProvider):
    """Answers eth_call like the official registry: no agentExists(), only agent 3."""

    def __init__(self, unknown_id_error=None):
        super().__init__()
        self.unknown_id_error = unknown_id_error or {
            "code": 3,
            "message": "execution reverted",
            # ERC721NonexistentToken(uint256)
            "data": "0x7e273289" + encode(["uint256"], [999]).hex(),
        }

    def make_request(self, method, params):
        if method == "eth_chainId":
            return self._result("0xba93")
        assert method == "eth_call", method
        data = params[0]["data"].removeprefix("0x")
        name, args = data[:8], bytes.fromhex(data[8:])
        if name == OWNER_OF:
            if decode(["uint256"], args)[0] != 3:
                return {"jsonrpc": "2.0", "id": 1, "error": self.unknown_id_error}
            return self._encoded("address", OWNER)
        if name == TOKEN_URI:
            return self._encoded("string", URI)
        if name == GET_METADATA:
            key = decode(["uint256", "string"], args)[1]
            return self._encoded("bytes", b"Demo" if key == "displayName" else b"")
        return {"jsonrpc": "2.0", "id": 1, "error": {"code": 3, "message": "execution reverted", "data": "0x"}}

    @staticmethod
    def _result(value):
        return {"jsonrpc": "2.0", "id": 1, "result": value}

    def _encoded(self, abi_type, value):
        return self._result("0x" + encode([abi_type], [value]).hex())


def make_client(provider) -> ERC8004Client:
    client = ERC8004Client.__new__(ERC8004Client)
    client.w3 = Web3(provider)
    client.identity_registry = client.w3.eth.contract(address=REGISTRY, abi=get_abi("ERC8004IdentityRegistry"))
    return client


def test_fake_registry_has_no_agent_exists():
    client = make_client(FakeRegistry())
    with pytest.raises(ContractLogicError):
        client.identity_registry.functions.agentExists(3).call()


def test_resolve_agent_on_official_registry():
    assert make_client(FakeRegistry()).resolve_agent(3) == {
        "exists": True,
        "agentId": 3,
        "owner": OWNER,
        "tokenURI": URI,
        "metadata": {"displayName": "Demo"},
    }


@pytest.mark.parametrize(
    "error",
    [
        None,
        # Error(string), as returned by the older demo registry
        {
            "code": 3,
            "message": "execution reverted: ERC721: invalid token ID",
            "data": "0x08c379a0" + encode(["string"], ["ERC721: invalid token ID"]).hex(),
        },
    ],
    ids=["custom-error", "error-string"],
)
def test_resolve_agent_unknown_id(error):
    assert make_client(FakeRegistry(error)).resolve_agent(999) == {"exists": False}


def test_resolve_agent_does_not_hide_rpc_failures():
    class Down(FakeRegistry):
        def make_request(self, method, params):
            raise ConnectionError("rpc down")

    with pytest.raises(ConnectionError):
        make_client(Down()).resolve_agent(3)
