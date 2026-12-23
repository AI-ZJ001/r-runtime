//! Shared by the dependency-free built-in worker and the search worker.
use std::{env, io};

unsafe extern "C" {
    fn setrlimit64(resource: i32, limits: *const u64) -> i32;
}

pub fn configure() -> io::Result<(String, i32, u64)> {
    let mut args = env::args().skip(1);
    let name = args.next().ok_or(io::ErrorKind::InvalidInput)?;
    let flags = args
        .next()
        .ok_or(io::ErrorKind::InvalidInput)?
        .parse()
        .map_err(|_| io::ErrorKind::InvalidInput)?;
    let output_limit = args
        .next()
        .ok_or(io::ErrorKind::InvalidInput)?
        .parse::<u64>()
        .map_err(|_| io::ErrorKind::InvalidInput)?;
    while let Some(resource) = args.next() {
        let limit = args
            .next()
            .ok_or(io::ErrorKind::InvalidInput)?
            .parse::<u64>()
            .map_err(|_| io::ErrorKind::InvalidInput)?;
        if unsafe {
            setrlimit64(
                resource.parse().map_err(|_| io::ErrorKind::InvalidInput)?,
                [limit, limit].as_ptr(),
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok((name, flags, output_limit))
}
