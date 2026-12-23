//! Standalone Linux executable, started only inside bubblewrap.
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{ffi::OsStrExt, fs::OpenOptionsExt, process::CommandExt},
    },
    path::{Component, Path},
    process::Command,
};

unsafe extern "C" {
    fn setrlimit64(resource: i32, limits: *const u64) -> i32;
}

// Walk pinned directories so a link cannot redirect an authorized path into scratch.
fn open(path: &Path, write: bool, nofollow: i32) -> io::Result<File> {
    let mut file = File::open("/")?;
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        let name = match component {
            Component::RootDir => continue,
            Component::Normal(name) => name,
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        };
        let target = format!("/proc/self/fd/{}", file.as_raw_fd());
        let mut options = OpenOptions::new();
        if write && components.peek().is_none() {
            options.write(true).create(true).truncate(true);
        } else {
            options.read(true);
        }
        file = options
            .custom_flags(nofollow)
            .open(Path::new(&target).join(name))?;
    }
    Ok(file)
}

fn main() -> io::Result<()> {
    let mut args = env::args().skip(1);
    let name = args.next().unwrap();
    let flags = args.next().unwrap().parse().unwrap();
    let output_limit = args.next().unwrap().parse::<u64>().unwrap();
    while let Some(resource) = args.next() {
        let limit = args.next().unwrap().parse::<u64>().unwrap();
        if unsafe { setrlimit64(resource.parse().unwrap(), [limit, limit].as_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    // Distinguish a nonzero bash exit from bwrap setup diagnostics.
    io::stderr().write_all(&[0])?;
    if name == "bash" {
        return Err(Command::new("/bin/bash").arg("-c").arg(input).exec());
    }
    let (path, content) = input.split_once('\0').unwrap();
    let mut file = open(Path::new(path), name == "write_file", flags)?;
    let mut out = io::stdout().lock();
    match name.as_str() {
        "read_file" => {
            io::copy(&mut file.take(output_limit + 1), &mut out)?;
        }
        "write_file" => file.write_all(content.as_bytes())?,
        "list_dir" => {
            for entry in fs::read_dir(format!("/proc/self/fd/{}", file.as_raw_fd()))? {
                out.write_all(entry?.file_name().as_bytes())?;
                out.write_all(&[0])?;
            }
        }
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    }
    out.flush()
}
