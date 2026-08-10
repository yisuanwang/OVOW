# flash_attn 兼容 shim:opg 的 diffusers0.36 需要 _wrapped_flash_attn_*,
# 但 flash_attn 2.6.3 只有 _flash_attn_*(_wrapped_ 在更新版才加)。别名即可。
# 用法:PYTHONPATH 包含本目录,解释器启动时自动 import usercustomize。
try:
    import flash_attn.flash_attn_interface as _fi
    if not hasattr(_fi, "_wrapped_flash_attn_backward"):
        _fi._wrapped_flash_attn_backward = _fi._flash_attn_backward
        _fi._wrapped_flash_attn_forward = _fi._flash_attn_forward
except Exception:
    pass
