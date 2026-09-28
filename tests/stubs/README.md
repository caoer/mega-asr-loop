Stand-ins for the runtime packages runtime.py imports (mlx_audio, mlx_whisper, qwen_asr, torch, sherpa_onnx), put on
PYTHONPATH for the runtime subprocess only. Each logs its calls to $FAKE_RT_LOG and answers with a canned text.
