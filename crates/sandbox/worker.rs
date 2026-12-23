//! Standalone Linux executable, started only inside bubblewrap.
#[path = "../search/src/worker_setup.rs"]
mod worker_setup;

use std::{
    ffi::{c_char, CString},
    fs::{self, File, OpenOptions, Permissions},
    io::{self, BufRead, BufReader, Read, Write},
    collections::HashMap,
    process::Stdio,
    time::{Duration, Instant},
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{OpenOptionsExt, PermissionsExt},
            process::CommandExt,
        },
    },
    path::{Component, Path},
    process::Command,
};

unsafe extern "C" {
    fn renameat(
        olddirfd: i32,
        oldpath: *const c_char,
        newdirfd: i32,
        newpath: *const c_char,
    ) -> i32;
    fn unlinkat(dirfd: i32, path: *const c_char, flags: i32) -> i32;
    fn signal(signum: i32, handler: usize) -> usize;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const SIGXFSZ: i32 = 25;
const SIGKILL: i32 = 9;
const SIG_IGN: usize = 1;
const POLLIN: i16 = 1;
const AT_FDCWD_NO_FLAGS: i32 = 0;
const MAX_EDIT_BYTES: u64 = 16 * 1024 * 1024;

// Walk pinned directories so a link cannot redirect an authorized path into scratch.
fn open_dir(path: &Path, nofollow: i32) -> io::Result<File> {
    let mut file = File::open("/")?;
    for component in path.components() {
        let name = match component {
            Component::RootDir => continue,
            Component::Normal(name) => name,
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        };
        let target = format!("/proc/self/fd/{}", file.as_raw_fd());
        file = OpenOptions::new()
            .read(true)
            .custom_flags(nofollow)
            .open(Path::new(&target).join(name))?;
    }
    Ok(file)
}

fn open_dir_create(path: &Path, nofollow: i32) -> io::Result<File> {
    let mut file = File::open("/")?;
    for component in path.components() {
        let name = match component {
            Component::RootDir => continue,
            Component::Normal(name) => name,
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        };
        let target = format!("/proc/self/fd/{}", file.as_raw_fd());
        let joined = Path::new(&target).join(name);
        match OpenOptions::new()
            .read(true)
            .custom_flags(nofollow)
            .open(&joined)
        {
            Ok(next) => file = next,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                match fs::create_dir(&joined) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error),
                }
                file = OpenOptions::new()
                    .read(true)
                    .custom_flags(nofollow)
                    .open(&joined)?;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(file)
}

fn proc_path(dir: &File, name: &std::ffi::OsStr) -> std::path::PathBuf {
    Path::new(&format!("/proc/self/fd/{}", dir.as_raw_fd())).join(name)
}

fn c_name(name: &std::ffi::OsStr) -> io::Result<CString> {
    CString::new(name.as_bytes()).map_err(|_| io::ErrorKind::InvalidInput.into())
}

struct Staged {
    dir: File,
    temp_name: String,
    target: CString,
}

impl Staged {
    // Commit the staged replacement with a single atomic rename.
    fn commit(mut self) -> io::Result<()> {
        let old = c_name(std::ffi::OsStr::new(&self.temp_name))?;
        if unsafe {
            renameat(
                self.dir.as_raw_fd(),
                old.as_ptr(),
                self.dir.as_raw_fd(),
                self.target.as_ptr(),
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        self.temp_name.clear();
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if self.temp_name.is_empty() {
            return;
        }
        if let Ok(raw) = CString::new(self.temp_name.as_str()) {
            unsafe {
                unlinkat(self.dir.as_raw_fd(), raw.as_ptr(), AT_FDCWD_NO_FLAGS);
            }
        }
    }
}

// Write a temporary sibling first. Nothing at the target changes until commit.
fn stage_atomic(
    path: &Path,
    content: &[u8],
    nofollow: i32,
    create_parents: bool,
) -> io::Result<Staged> {
    use std::io::{ErrorKind, Error};

    let parent = path.parent().ok_or(ErrorKind::InvalidInput)?;
    let name = path.file_name().ok_or(ErrorKind::InvalidInput)?;
    let dir = if create_parents {
        open_dir_create(parent, nofollow)?
    } else {
        open_dir(parent, nofollow)?
    };
    let target = proc_path(&dir, name);
    let mode = match fs::symlink_metadata(&target) {
        Ok(metadata) if metadata.file_type().is_file() => {
            Some(metadata.permissions().mode() & 0o7777)
        }
        Ok(_) => return Err(ErrorKind::InvalidInput.into()),
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let pid = std::process::id();
    let (temp_name, mut file) = {
        let mut created = None;
        for counter in 0..100 {
            let candidate = format!(".r_runtime_tmp.{pid}.{counter}");
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(nofollow)
                .open(proc_path(&dir, candidate.as_ref()))
            {
                Ok(file) => {
                    created = Some((candidate, file));
                    break;
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        created.ok_or(ErrorKind::AlreadyExists)?
    };
    let staged = Staged {
        dir,
        temp_name,
        target: c_name(name)?,
    };
    file.write_all(content)?;
    if let Some(mode) = mode {
        file.set_permissions(Permissions::from_mode(mode))?;
    }
    file.flush()?;
    Ok(staged)
}

// Replace the target atomically so a failed write never truncates existing content.
fn write_atomic(
    path: &Path,
    content: &[u8],
    nofollow: i32,
    create_parents: bool,
) -> io::Result<()> {
    stage_atomic(path, content, nofollow, create_parents)?.commit()
}

fn read_file(
    path: &str,
    offset: u64,
    limit: u64,
    nofollow: i32,
    output_limit: u64,
) -> io::Result<()> {
    let file = open_dir(Path::new(path), nofollow)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::from_raw_os_error(21)); // EISDIR
    }
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let mut line_no = 0_u64;
    let mut end = 0_u64;
    let mut total = 0_u64;
    let mut truncated = false;
    let mut out = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        line_no += 1;
        total = line_no;
        if line.contains(&0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "binary"));
        }
        let text = std::str::from_utf8(&line)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "binary"))?;
        let text = text.strip_suffix('\n').unwrap_or(text);
        let text = text.strip_suffix('\r').unwrap_or(text);
        let selected = line_no >= offset && (limit == 0 || line_no < offset.saturating_add(limit));
        if !selected {
            continue;
        }
        if out.len() as u64 >= output_limit {
            truncated = true;
            continue;
        }
        let numbered = format!("{line_no}\t{text}\n");
        if out.len() as u64 + numbered.len() as u64 > output_limit {
            truncated = true;
            let mut cut = output_limit as usize - out.len();
            while cut > 0 && !numbered.is_char_boundary(cut) {
                cut -= 1;
            }
            out.extend_from_slice(&numbered.as_bytes()[..cut]);
            end = line_no;
            break;
        }
        out.extend_from_slice(numbered.as_bytes());
        end = line_no;
    }
    if limit > 0 && total > offset.saturating_add(limit).saturating_sub(1) {
        truncated = true;
    }
    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "RRREAD {offset} {end} {total} {}",
        u8::from(truncated)
    )?;
    stdout.write_all(&out)?;
    stdout.flush()
}

fn edit_file(
    path: &str,
    old: &str,
    new: &str,
    replace_all: bool,
    nofollow: i32,
) -> io::Result<u64> {
    if old.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid_input",
        ));
    }
    let file = open_dir(Path::new(path), nofollow)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::from_raw_os_error(21));
    }
    if metadata.len() > MAX_EDIT_BYTES {
        return Err(io::Error::from_raw_os_error(27));
    }
    let mut content = String::new();
    file.take(MAX_EDIT_BYTES + 1).read_to_string(&mut content)?;
    let count = content.matches(old).count() as u64;
    if count == 0 {
        return Err(io::Error::other("no_match"));
    }
    if !replace_all && count > 1 {
        return Err(io::Error::other("not_unique"));
    }
    let updated = if replace_all {
        content.replace(old, new)
    } else {
        content.replacen(old, new, 1)
    };
    write_atomic(Path::new(path), updated.as_bytes(), nofollow, false)?;
    Ok(if replace_all { count } else { 1 })
}

fn error_code(error: &io::Error) -> &'static str {
    match error.to_string().as_str() {
        "binary" => return "binary",
        "no_match" => return "no_match",
        "not_unique" => return "not_unique",
        "invalid_input" => return "invalid_input",
        _ => {}
    }
    match error.raw_os_error() {
        Some(1 | 13) => "permission_denied",
        Some(2) => "not_found",
        Some(17) => "already_exists",
        Some(20) => "not_directory",
        Some(21) => "is_directory",
        Some(27) => "too_large",
        Some(28) => "no_space",
        Some(40) => "symlink",
        _ => match error.kind() {
            io::ErrorKind::NotFound => "not_found",
            io::ErrorKind::PermissionDenied => "permission_denied",
            io::ErrorKind::AlreadyExists => "already_exists",
            io::ErrorKind::InvalidInput => "invalid_input",
            _ => "other",
        },
    }
}

fn read_u32(data: &[u8], position: &mut usize) -> io::Result<u32> {
    if data.len().saturating_sub(*position) < 4 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let value = u32::from_be_bytes(data[*position..*position + 4].try_into().unwrap());
    *position += 4;
    Ok(value)
}

fn read_field(data: &[u8], position: &mut usize) -> io::Result<Vec<u8>> {
    let length = read_u32(data, position)? as usize;
    if data.len().saturating_sub(*position) < length {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let value = data[*position..*position + length].to_vec();
    *position += length;
    Ok(value)
}

fn read_text_field(data: &[u8], position: &mut usize) -> io::Result<String> {
    String::from_utf8(read_field(data, position)?).map_err(|_| io::ErrorKind::InvalidInput.into())
}

enum PatchOperation {
    Write { path: String, content: Vec<u8> },
    Edit {
        path: String,
        old: String,
        new: String,
        replace_all: bool,
    },
    Delete { path: String },
}

fn apply_patch(data: &[u8], nofollow: i32) -> io::Result<()> {
    let mut position = 0_usize;
    let count = read_u32(data, &mut position)? as usize;
    if count == 0 || count > 10_000 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut operations = Vec::with_capacity(count);
    for _ in 0..count {
        if position >= data.len() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let kind = data[position];
        position += 1;
        let path = read_text_field(data, &mut position)?;
        match kind {
            0 => {
                let content = read_field(data, &mut position)?;
                operations.push(PatchOperation::Write { path, content });
            }
            1 => {
                let old = read_text_field(data, &mut position)?;
                let new = read_text_field(data, &mut position)?;
                let replace_all = *data
                    .get(position)
                    .ok_or(io::ErrorKind::InvalidInput)?;
                position += 1;
                operations.push(PatchOperation::Edit {
                    path,
                    old,
                    new,
                    replace_all: replace_all == 1,
                });
            }
            2 => operations.push(PatchOperation::Delete { path }),
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        }
    }
    enum Planned {
        Write { path: String, content: Vec<u8> },
        Edit { path: String, content: Vec<u8> },
        Delete { path: String },
    }
    enum Commit {
        Replace(Staged),
        Delete { dir: File, name: CString },
    }
    let mut planned = Vec::with_capacity(operations.len());
    for operation in operations {
        match operation {
            PatchOperation::Write { path, content } => {
                planned.push(Planned::Write { path, content });
            }
            PatchOperation::Edit {
                path,
                old,
                new,
                replace_all,
            } => {
                if old.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid_input",
                    ));
                }
                let file = open_dir(Path::new(&path), nofollow)?;
                let metadata = file.metadata()?;
                if !metadata.is_file() {
                    return Err(io::Error::from_raw_os_error(21));
                }
                if metadata.len() > MAX_EDIT_BYTES {
                    return Err(io::Error::from_raw_os_error(27));
                }
                let mut content = String::new();
                file.take(MAX_EDIT_BYTES + 1).read_to_string(&mut content)?;
                let matches = content.matches(&old).count() as u64;
                if matches == 0 {
                    return Err(io::Error::other("no_match"));
                }
                if !replace_all && matches > 1 {
                    return Err(io::Error::other("not_unique"));
                }
                let updated = if replace_all {
                    content.replace(&old, &new)
                } else {
                    content.replacen(&old, &new, 1)
                };
                planned.push(Planned::Edit {
                    path,
                    content: updated.into_bytes(),
                });
            }
            PatchOperation::Delete { path } => {
                let target = Path::new(&path);
                let parent = target.parent().ok_or(io::ErrorKind::InvalidInput)?;
                let name = target.file_name().ok_or(io::ErrorKind::InvalidInput)?;
                let dir = open_dir(parent, nofollow)?;
                let metadata = fs::symlink_metadata(proc_path(&dir, name))?;
                if !metadata.file_type().is_file() {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                planned.push(Planned::Delete { path });
            }
        }
    }
    // Stage every replacement before touching any target. Validation and temp
    // file creation failures therefore leave all original files unchanged.
    let mut commits = Vec::with_capacity(planned.len());
    for operation in planned {
        match operation {
            Planned::Write { path, content } => {
                commits.push(Commit::Replace(stage_atomic(
                    Path::new(&path),
                    &content,
                    nofollow,
                    true,
                )?));
            }
            Planned::Edit { path, content } => {
                commits.push(Commit::Replace(stage_atomic(
                    Path::new(&path),
                    &content,
                    nofollow,
                    false,
                )?));
            }
            Planned::Delete { path } => {
                let target = Path::new(&path);
                let parent = target.parent().ok_or(io::ErrorKind::InvalidInput)?;
                let name = target.file_name().ok_or(io::ErrorKind::InvalidInput)?;
                let dir = open_dir(parent, nofollow)?;
                commits.push(Commit::Delete {
                    dir,
                    name: c_name(name)?,
                });
            }
        }
    }
    for commit in commits {
        match commit {
            Commit::Replace(staged) => staged.commit()?,
            Commit::Delete { dir, name } => {
                if unsafe { unlinkat(dir.as_raw_fd(), name.as_ptr(), AT_FDCWD_NO_FLAGS) } != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
        }
    }
    Ok(())
}

fn main() {
    // RLIMIT_FSIZE sends SIGXFSZ by default; turn it into a write error so the
    // temp file can be removed and existing content stays intact.
    unsafe {
        signal(SIGXFSZ, SIG_IGN);
    }
    if io::stderr().write_all(&[0]).is_err() {
        std::process::exit(1);
    }
    if let Err(error) = run() {
        let _ = io::stderr().write_all(format!("ERR {}\n", error_code(&error)).as_bytes());
        std::process::exit(1);
    }
}

fn run() -> io::Result<()> {
    let (name, flags, output_limit) = worker_setup::configure()?;
    if name == "bash-session" {
        return bash_session(output_limit);
    }
    if name == "apply_patch" {
        let mut data = Vec::new();
        io::stdin().read_to_end(&mut data)?;
        return apply_patch(&data, flags);
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    if name == "bash" {
        let (command, cwd) = input.split_once('\0').unwrap_or((&input, ""));
        if !cwd.is_empty() {
            std::env::set_current_dir(cwd)?;
        }
        return Err(Command::new("/bin/bash")
            .arg("-c")
            .arg(command)
            .exec());
    }
    let mut out = io::stdout().lock();
    match name.as_str() {
        "read_file" => {
            let mut parts = input.split('\0');
            let path = parts.next().ok_or(io::ErrorKind::InvalidInput)?;
            let offset = parts
                .next()
                .unwrap_or("")
                .parse::<u64>()
                .unwrap_or(1)
                .max(1);
            let limit = parts
                .next()
                .unwrap_or("")
                .parse::<u64>()
                .unwrap_or(0);
            return read_file(path, offset, limit, flags, output_limit);
        }
        "write_file" => {
            let (path, content) = input
                .split_once('\0')
                .ok_or(io::ErrorKind::InvalidInput)?;
            write_atomic(Path::new(path), content.as_bytes(), flags, true)?;
        }
        "edit_file" => {
            let mut parts = input.split('\0');
            let path = parts.next().ok_or(io::ErrorKind::InvalidInput)?;
            let old = parts.next().ok_or(io::ErrorKind::InvalidInput)?;
            let new = parts.next().ok_or(io::ErrorKind::InvalidInput)?;
            let replace_all = parts.next().unwrap_or("0") == "1";
            let count = edit_file(path, old, new, replace_all, flags)?;
            writeln!(out, "{count}")?;
        }
        "list_dir" => {
            let file = open_dir(Path::new(&input), flags)?;
            let dir_path = format!("/proc/self/fd/{}", file.as_raw_fd());
            for entry in fs::read_dir(dir_path)? {
                out.write_all(entry?.file_name().as_bytes())?;
                out.write_all(&[0])?;
            }
        }
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    }
    out.flush()
}


struct Sentinel {
    code: Option<i32>,
    dead: bool,
    timed_out: bool,
}

fn parse_sentinel(line: &[u8]) -> Option<i32> {
    let text = std::str::from_utf8(line).ok()?;
    let start = text.find('\x1e')?;
    let rest = &text[start + 1..];
    let end = rest.find('\x1e')?;
    rest[..end].trim().parse().ok()
}

fn parent_map() -> HashMap<u32, u32> {
    let mut map = HashMap::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return map;
    };
    for entry in entries.flatten() {
        let Some(pid) = entry.file_name().to_string_lossy().parse::<u32>().ok() else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            continue;
        };
        let Some(end) = stat.rfind(')') else { continue };
        let fields: Vec<&str> = stat[end + 1..].split_whitespace().collect();
        if let Some(ppid) = fields.get(1).and_then(|v| v.parse::<u32>().ok()) {
            map.insert(pid, ppid);
        }
    }
    map
}

fn kill_descendants(root: u32) {
    for _ in 0..3 {
        let parents = parent_map();
        let mut children: Vec<u32> = Vec::new();
        let mut stack = vec![root];
        while let Some(parent) = stack.pop() {
            for (&pid, &ppid) in &parents {
                if ppid == parent && pid != root && !children.contains(&pid) {
                    children.push(pid);
                    stack.push(pid);
                }
            }
        }
        if children.is_empty() {
            return;
        }
        for pid in children {
            unsafe {
                kill(pid as i32, SIGKILL);
            }
        }
    }
}

fn read_sentinel(
    stdout: &mut std::process::ChildStdout,
    buffer: &mut Vec<u8>,
    timeout_ms: u64,
    bash_pid: u32,
) -> io::Result<Sentinel> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut killed = false;
    let mut kill_deadline: Option<Instant> = None;
    loop {
        if let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = buffer.drain(..=pos).collect();
            line.pop();
            if let Some(code) = parse_sentinel(&line) {
                return Ok(Sentinel {
                    code: Some(code),
                    dead: false,
                    timed_out: killed,
                });
            }
            continue;
        }
        let now = Instant::now();
        let wait_until = kill_deadline.unwrap_or(deadline);
        if now >= wait_until {
            if !killed {
                kill_descendants(bash_pid);
                killed = true;
                kill_deadline = Some(Instant::now() + Duration::from_millis((timeout_ms / 4).clamp(50, 500)));
                continue;
            }
            unsafe {
                kill(bash_pid as i32, SIGKILL);
            }
            return Ok(Sentinel {
                code: None,
                dead: true,
                timed_out: true,
            });
        }
        let mut fds = PollFd {
            fd: stdout.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        let remaining = wait_until.saturating_duration_since(now).as_millis().clamp(1, 100) as i32;
        let result = unsafe { poll(&mut fds, 1, remaining) };
        if result < 0 {
            return Err(io::Error::last_os_error());
        }
        if result == 0 {
            continue;
        }
        let mut chunk = [0_u8; 4096];
        match stdout.read(&mut chunk) {
            Ok(0) => {
                return Ok(Sentinel {
                    code: None,
                    dead: true,
                    timed_out: false,
                });
            }
            Ok(count) => buffer.extend_from_slice(&chunk[..count]),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => continue,
            Err(error) => return Err(error),
        }
    }
}

fn read_capped(path: &str, limit: u64) -> io::Result<(Vec<u8>, bool)> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((Vec::new(), false)),
        Err(error) => return Err(error),
    };
    let mut data = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut data)?;
    let truncated = data.len() as u64 > limit;
    if truncated {
        data.truncate(limit as usize);
    }
    Ok((data, truncated))
}

fn write_session_response(
    out: &mut impl Write,
    status: u32,
    exit_code: i32,
    truncated: bool,
    stdout: &[u8],
    stderr: &[u8],
    message: &str,
) -> io::Result<()> {
    let message = message.as_bytes();
    let mut header = [0_u8; 24];
    header[0..4].copy_from_slice(&status.to_be_bytes());
    header[4..8].copy_from_slice(&exit_code.to_be_bytes());
    header[8..12].copy_from_slice(&u32::from(truncated).to_be_bytes());
    header[12..16].copy_from_slice(&(stdout.len() as u32).to_be_bytes());
    header[16..20].copy_from_slice(&(stderr.len() as u32).to_be_bytes());
    header[20..24].copy_from_slice(&(message.len() as u32).to_be_bytes());
    out.write_all(&header)?;
    out.write_all(stdout)?;
    out.write_all(stderr)?;
    out.write_all(message)?;
    out.flush()
}

fn bash_session(output_limit: u64) -> io::Result<()> {
    let mut bash = Command::new("/bin/bash")
        .args(["--noprofile", "--norc"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let bash_pid = bash.id();
    let mut bash_in = bash.stdin.take().unwrap();
    let mut bash_out = bash.stdout.take().unwrap();
    let mut worker_in = io::stdin();
    let mut worker_out = io::stdout().lock();
    let mut line = Vec::new();
    loop {
        let mut header = [0_u8; 8];
        match worker_in.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(error) => return Err(error),
        }
        let len = u32::from_be_bytes(header[0..4].try_into().unwrap()) as usize;
        let timeout_ms = u32::from_be_bytes(header[4..8].try_into().unwrap()) as u64;
        if len > 1024 * 1024 {
            write_session_response(
                &mut worker_out,
                1,
                0,
                false,
                &[],
                &[],
                "command exceeds 1 MiB",
            )?;
            return Ok(());
        }
        let mut command = vec![0_u8; len];
        worker_in.read_exact(&mut command)?;
        let command = String::from_utf8(command)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid command"))?;
        if bash.try_wait()?.is_some() {
            write_session_response(
                &mut worker_out,
                1,
                0,
                false,
                &[],
                &[],
                "session ended",
            )?;
            return Ok(());
        }
        let script = format!(
            "{{\n{command}\n}} > /tmp/.rr_session_out 2> /tmp/.rr_session_err\nbuiltin printf '\\036%s\\036\\n' \"$?\"\n"
        );
        if bash_in.write_all(script.as_bytes()).is_err() || bash_in.flush().is_err() {
            write_session_response(
                &mut worker_out,
                1,
                0,
                false,
                &[],
                &[],
                "session ended",
            )?;
            return Ok(());
        }
        line.clear();
        let sentinel = read_sentinel(&mut bash_out, &mut line, timeout_ms, bash_pid)?;
        let Some(code) = sentinel.code.filter(|_| !sentinel.dead) else {
            write_session_response(
                &mut worker_out,
                1,
                0,
                false,
                &[],
                &[],
                "session ended",
            )?;
            return Ok(());
        };
        let (stdout, out_truncated) = read_capped("/tmp/.rr_session_out", output_limit)?;
        let (mut stderr, err_truncated) =
            read_capped("/tmp/.rr_session_err", output_limit.min(64 * 1024))?;
        let mut exit_code = code;
        let mut truncated = out_truncated || err_truncated;
        if sentinel.timed_out {
            exit_code = 124;
            truncated = true;
        }
        if exit_code == 124 && stderr.len() < 64 * 1024 {
            stderr.extend_from_slice(b"command timed out\n");
        }
        write_session_response(
            &mut worker_out,
            0,
            exit_code,
            truncated,
            &stdout,
            &stderr,
            "",
        )?;
    }
}
