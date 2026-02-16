pub fn arch_bits() -> u32 {
    #[cfg(target_pointer_width = "16")]
    return 16;

    #[cfg(target_pointer_width = "32")]
    return 32;

    #[cfg(target_pointer_width = "64")]
    return 64;

    #[cfg(not(any(
        target_pointer_width = "16",
        target_pointer_width = "32",
        target_pointer_width = "64",
    )))]
    return 0;
}

pub fn pointer_size() -> usize {
    std::mem::size_of::<*const ()>()
}

pub fn is_arch(bits: u32) -> bool {
    arch_bits() == bits
}
