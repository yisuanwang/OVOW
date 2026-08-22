try:
    import flash_attn.flash_attn_interface as _fi
    if not hasattr(_fi, "_wrapped_flash_attn_backward"):
        _fi._wrapped_flash_attn_backward = _fi._flash_attn_backward
        _fi._wrapped_flash_attn_forward = _fi._flash_attn_forward
except Exception:
    pass
