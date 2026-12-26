"""
Unit tests for PollenRobotdClient JSON-RPC protocol formatting.
"""

from unittest.mock import MagicMock
from microduck_brain.pollen_bridge import PollenRobotdClient


def test_pollen_client_notification_formatting():
    client = PollenRobotdClient()
    mock_sock = MagicMock()
    client.sock = mock_sock

    client.move(vx=0.2, vy=0.0, vyaw=0.4)
    assert mock_sock.sendall.called
    sent_data = mock_sock.sendall.call_args[0][0].decode("utf-8")
    assert '"method": "robot.move"' in sent_data
    assert '"vx": 0.2' in sent_data
    assert '"vyaw": 0.4' in sent_data


def test_pollen_client_head_formatting():
    client = PollenRobotdClient()
    mock_sock = MagicMock()
    client.sock = mock_sock

    client.head(neck_pitch=0.1, head_pitch=0.2, head_yaw=0.3, head_roll=0.0)
    assert mock_sock.sendall.called
    sent_data = mock_sock.sendall.call_args[0][0].decode("utf-8")
    assert '"method": "robot.head"' in sent_data
    assert '"neck_pitch": 0.1' in sent_data


def test_pollen_client_skill_request():
    client = PollenRobotdClient()
    mock_sock = MagicMock()
    mock_sock.recv.return_value = b'{"jsonrpc":"2.0","id":1,"result":{"accepted":true}}\n'
    client.sock = mock_sock

    resp = client.do_skill("ground_pick")
    assert resp is not None
    assert resp["result"]["accepted"] is True
    sent_data = mock_sock.sendall.call_args[0][0].decode("utf-8")
    assert '"method": "robot.do"' in sent_data
    assert '"skill": "ground_pick"' in sent_data


def test_pollen_client_subscribe_rejects_jsonrpc_error():
    client = PollenRobotdClient()
    mock_sock = MagicMock()
    mock_sock.recv.return_value = b'{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"Method not found"}}\n'
    client.sock = mock_sock

    assert client.subscribe_state(lambda _state: None) is False

    # Official Pollen SubscribeResult uses `accepted: bool`
    mock_sock.recv.return_value = b'{"jsonrpc":"2.0","id":2,"error":null,"result":{"accepted":false}}\n'
    assert client.subscribe_state(lambda _state: None, hz=50) is False

    # JSON-RPC 2.0 responses with explicit `"error": null` must still succeed
    mock_sock.recv.return_value = b'{"jsonrpc":"2.0","id":3,"error":null,"result":{"accepted":true}}\n'
    assert client.subscribe_state(lambda _state: None, hz=50) is True


def test_pollen_client_sound_look_and_tof_stream_schema():
    from microduck_brain.pollen_bridge import POLLEN_IPC_API_VERSION, PollenTofClient

    sent: list[str] = []
    client = PollenRobotdClient()
    mock_sock = MagicMock()
    mock_sock.sendall.side_effect = lambda b: sent.append(b.decode("utf-8"))
    mock_sock.recv.side_effect = [
        b'{"jsonrpc":"2.0","id":1,"result":{"api_version":73}}\n',
        b'{"jsonrpc":"2.0","id":2,"result":{"accepted":true}}\n',
        b'{"jsonrpc":"2.0","id":3,"result":{"accepted":true}}\n',
        b'{"jsonrpc":"2.0","id":4,"result":{"head":{"neck_pitch":0.1,"head_pitch":0.0,"head_yaw":0.0,"head_roll":0.0},"clamped":false}}\n',
    ]
    client.sock = mock_sock

    client.hello("duckbrain")
    client.play_sound("quack")
    client.play_sound("chirp")
    client.look(0.25, -0.1, 0.05, neck_pitch=0.1)

    assert f'"api_version": {POLLEN_IPC_API_VERSION}' in sent[0]
    assert '"client": "duckbrain"' in sent[0]
    assert '"tag": "chirp"' in sent[1] and '"sound"' not in sent[1]
    assert '"tag": "chirp"' in sent[2] and '"sound"' not in sent[2]
    assert '"x": 0.25' in sent[3] and '"neck_pitch": 0.1' in sent[3] and '"point"' not in sent[3]

    # Verify PollenTofClient emits official `tof.stream` (never `tof.subscribe`)
    tof_sent: list[str] = []
    import socket as _sock
    srv = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    import threading as _thr
    def _serve():
        conn, _ = srv.accept()
        with conn:
            data = conn.recv(1024).decode("utf-8")
            tof_sent.append(data)
            conn.sendall(b'{"jsonrpc":"2.0","id":1,"result":{"accepted":true,"rows":8,"cols":8,"hz":15}}\n')

    t = _thr.Thread(target=_serve, daemon=True)
    t.start()
    tof_cli = PollenTofClient(f"127.0.0.1:{port}")
    try:
        assert tof_cli.connect(timeout=2.0) is True
        t.join(timeout=2.0)
    finally:
        tof_cli.close()
        srv.close()
    assert tof_sent and '"method": "tof.stream"' in tof_sent[0] and "tof.subscribe" not in tof_sent[0]


def test_pollen_client_ignores_untracked_late_replies():
    client = PollenRobotdClient()
    client._handle_incoming_message('{"jsonrpc":"2.0","id":999,"result":{"ok":true}}')
    assert 999 not in client.pending_responses


def test_pollen_client_v024_methods_and_pad_yield():
    client = PollenRobotdClient()
    mock_sock = MagicMock()
    mock_sock.recv.side_effect = [
        b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n',
        b'{"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n',
        b'{"jsonrpc":"2.0","id":3,"result":{"model_api":3}}\n',
    ]
    client.sock = mock_sock

    assert client.hello("duckbrain")["result"]["ok"] is True
    assert client.set_autonomous(True)["result"]["ok"] is True
    assert client.get_model_api() == 3

    # Verify autod-compatible gamepad yield check
    client.last_state = {"move": {"source": "padd", "limited_by": []}}
    assert client.is_pad_driving() is True
    client.last_state = {"move": {"source": "padd", "limited_by": ["deadman"]}}
    assert client.is_pad_driving() is False
    client.last_state = {"move": {"source": "duckbrain", "limited_by": []}}
    assert client.is_pad_driving() is False


def test_pollen_contract_validator_legacy61_and_mouth_v1(tmp_path):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from microduck_brain.duckmotion_onnx_compiler import (
        MOUTH_V1_LAYOUT_NAME,
        generate_pollen_manifest,
        inspect_pollen_policy_contract,
    )

    def _make_dummy_onnx(path, in_dim, out_dim, meta):
        w = numpy_helper.from_array(np.zeros((in_dim, out_dim), dtype=np.float32), name="W")
        node = helper.make_node("MatMul", ["obs", "W"], ["actions"])
        g = helper.make_graph(
            [node],
            "g",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, in_dim])],
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, out_dim])],
            initializer=[w],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        for k, v in meta.items():
            p = m.metadata_props.add()
            p.key, p.value = k, v
        onnx.save(m, str(path))

    p61 = tmp_path / "legacy61.onnx"
    _make_dummy_onnx(p61, 61, 14, {"mouth": "robot"})
    c61 = inspect_pollen_policy_contract(p61)
    assert c61["valid"] is True
    assert c61["model_api"] == 1
    assert c61["mouth"] == "robot"

    p61_bad = tmp_path / "legacy61_bad.onnx"
    _make_dummy_onnx(p61_bad, 61, 14, {"mouth": "policy"})
    assert inspect_pollen_policy_contract(p61_bad)["valid"] is False

    p65 = tmp_path / "mouth_v1.onnx"
    _make_dummy_onnx(p65, 65, 15, {"layout": MOUTH_V1_LAYOUT_NAME, "mouth": "policy"})
    c65 = inspect_pollen_policy_contract(p65)
    assert c65["valid"] is True
    assert c65["model_api"] == 3
    assert c65["family"] == MOUTH_V1_LAYOUT_NAME

    manifest = generate_pollen_manifest(
        p65,
        name="duck-beak-fetch",
        description="Mouth-aware 65->15 policy",
        kind="episodic",
        duration_s=3.5,
    )
    assert manifest["schema_version"] == 2
    assert manifest["model_api"] == 3
    assert manifest["obs_len"] == 65
    assert manifest["action_len"] == 15
    assert manifest["mouth"] == "policy"
