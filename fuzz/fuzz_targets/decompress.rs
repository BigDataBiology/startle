#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| startle_fuzz::decompress(data));
