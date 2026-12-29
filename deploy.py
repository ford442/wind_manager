#!/usr/bin/env python3
"""Build wind_manager and upload dist/ to https://test.1ink.us/wind-manager/.

Usage:
    python deploy.py                # npm run build, then upload dist/
    python deploy.py --skip-build   # upload the existing dist/
    python deploy.py --dry-run      # list what would be uploaded
    python deploy.py --prune --dry-run   # also connect, and list the stale files
    python deploy.py --prune        # upload, then delete the stale files

The server must already be in ~/.ssh/known_hosts: an unknown or changed host
key stops the deploy before any password or key is offered. Add it once with
    ssh -p 22 ford442@1ink.us
and compare the fingerprint it shows with the one your host publishes before
answering yes. (`ssh-keyscan` adds a key without that check.)

--prune deletes what earlier builds left behind: files under assets/ and old
workbox-<hash>.js that this build does not have. Nothing else on the server is
touched.

Credentials come from the environment or an interactive prompt, never the repo:
    DEPLOY_HOST          default 1ink.us
    DEPLOY_PORT          default 22
    DEPLOY_USER          default ford442
    DEPLOY_SSH_KEY       path to a private key (optional; else password)
    DEPLOY_SSH_PASSWORD  password (optional; else prompted)
    DEPLOY_REMOTE_DIR    default test.1ink.us/wind-manager (relative to the SFTP home)

Needs: pip install paramiko
"""
import argparse
import base64
import getpass
import hashlib
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys

HOSTNAME = os.environ.get('DEPLOY_HOST', '1ink.us')
PORT = int(os.environ.get('DEPLOY_PORT', '22'))
USERNAME = os.environ.get('DEPLOY_USER', 'ford442')
REMOTE_DIRECTORY = os.environ.get('DEPLOY_REMOTE_DIR', 'test.1ink.us/wind-manager')
PUBLIC_URL = 'https://test.1ink.us/wind-manager/'

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIRECTORY = os.path.join(ROOT, 'dist')
# The service worker's runtime, the one hashed file outside assets/.
HASHED_AT_ROOT = re.compile(r'workbox-[0-9a-f]+\.js')


def build():
    npm = shutil.which('npm')
    if not npm:
        sys.exit('Error: npm not found on PATH.')
    print('Building (npm run build)...')
    # vite.config.ts uses base './', so the same dist/ works under /wind-manager/.
    subprocess.run([npm, 'run', 'build'], cwd=ROOT, check=True)


def local_files(local_root):
    """Yield (local_path, relative_posix_path) for every file under local_root."""
    for dirpath, _dirs, files in os.walk(local_root):
        for name in sorted(files):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, local_root).replace(os.sep, '/')
            yield full, rel


def mkdir_p(sftp, remote_path):
    """Create remote_path and any missing parents (like mkdir -p)."""
    parts = remote_path.strip('/').split('/')
    current = '/' if remote_path.startswith('/') else ''
    for part in parts:
        current = posixpath.join(current, part) if current else part
        try:
            sftp.stat(current)
        except IOError:
            sftp.mkdir(current)


def upload(sftp, local_root, remote_root):
    mkdir_p(sftp, remote_root)
    made = {remote_root}
    count = 0
    # Upload the entry pages and service worker last so a half-finished deploy
    # never points at assets that are not there yet.
    late = {'index.html', 'volume.html', 'sw.js', 'registerSW.js'}
    files = sorted(local_files(local_root), key=lambda f: (f[1] in late, f[1]))
    for local_path, rel in files:
        remote_path = posixpath.join(remote_root, rel)
        remote_dir = posixpath.dirname(remote_path)
        if remote_dir not in made:
            mkdir_p(sftp, remote_dir)
            made.add(remote_dir)
        print(f'  {rel}')
        sftp.put(local_path, remote_path)
        count += 1
    return count


def remote_listing(sftp, remote_path):
    """The entries of a remote folder; none if it does not exist."""
    try:
        return sftp.listdir_attr(remote_path)
    except FileNotFoundError:
        return []


def remote_files(sftp, remote_root, folder):
    """Yield the regular files under remote_root/folder, relative to remote_root."""
    for entry in remote_listing(sftp, posixpath.join(remote_root, folder)):
        rel = posixpath.join(folder, entry.filename)
        if stat.S_ISDIR(entry.st_mode):
            yield from remote_files(sftp, remote_root, rel)
        elif stat.S_ISREG(entry.st_mode):
            yield rel


def stale_files(sftp, remote_root, local_root):
    """Hashed build outputs on the server that the local build no longer has."""
    current = {rel for _, rel in local_files(local_root)}
    hashed = list(remote_files(sftp, remote_root, 'assets'))
    hashed += [e.filename for e in remote_listing(sftp, remote_root)
               if stat.S_ISREG(e.st_mode) and HASHED_AT_ROOT.fullmatch(e.filename)]
    return sorted(rel for rel in hashed if rel not in current)


def prune(sftp, local_root, remote_root, dry_run):
    stale = stale_files(sftp, remote_root, local_root)
    for rel in stale:
        print(f'  {rel}')
        if not dry_run:
            sftp.remove(posixpath.join(remote_root, rel))
    verb = 'would be deleted from' if dry_run else 'deleted from'
    print(f'{len(stale)} stale files {verb} {remote_root}')


def connect():
    import paramiko

    class RejectUnknownHost(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
            raise paramiko.SSHException(
                f'{hostname} is not in ~/.ssh/known_hosts, so nothing was sent to it.\n'
                f'It offered {key.get_name()} SHA256:{digest}\n'
                f'If that is your server, add it once: ssh -p {PORT} {USERNAME}@{HOSTNAME}')

    key_path = os.environ.get('DEPLOY_SSH_KEY')
    kwargs = {}
    if key_path:
        kwargs['key_filename'] = os.path.expanduser(key_path)
        kwargs['passphrase'] = os.environ.get('DEPLOY_SSH_KEY_PASSPHRASE')
    else:
        password = os.environ.get('DEPLOY_SSH_PASSWORD')
        if not password:
            password = getpass.getpass(f'Password for {USERNAME}@{HOSTNAME}: ')
        kwargs['password'] = password

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(RejectUnknownHost())
    print(f'Connecting to {USERNAME}@{HOSTNAME}:{PORT}...')
    client.connect(HOSTNAME, port=PORT, username=USERNAME, **kwargs)
    return client


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--skip-build', action='store_true', help='upload the existing dist/')
    parser.add_argument('--dry-run', action='store_true',
                        help='change nothing; list files (connects only with --prune)')
    parser.add_argument('--prune', action='store_true',
                        help='after uploading, delete stale hashed assets on the server')
    args = parser.parse_args()

    if not args.skip_build:
        build()
    if not os.path.isdir(LOCAL_DIRECTORY) or not os.listdir(LOCAL_DIRECTORY):
        sys.exit("Error: dist/ is missing or empty. Run 'npm run build' (or omit --skip-build).")

    if args.dry_run:
        files = list(local_files(LOCAL_DIRECTORY))
        for _, rel in files:
            print(f'  {rel}')
        print(f'\n{len(files)} files would go to {REMOTE_DIRECTORY}')
        if not args.prune:
            return

    # Against an incomplete build, every asset on the server would look stale.
    if args.prune and not (os.path.isfile(os.path.join(LOCAL_DIRECTORY, 'index.html'))
                           and os.path.isdir(os.path.join(LOCAL_DIRECTORY, 'assets'))):
        sys.exit('Error: dist/ is incomplete (no index.html or assets/); not pruning against it.')

    client = None
    try:
        client = connect()
        sftp = client.open_sftp()
        if not args.dry_run:
            print(f'Uploading dist/ -> {REMOTE_DIRECTORY}')
            count = upload(sftp, LOCAL_DIRECTORY, REMOTE_DIRECTORY)
            print(f'\nDeployed {count} files: {PUBLIC_URL}')
        # Only after the new pages are up: nothing they need is removed.
        if args.prune:
            prune(sftp, LOCAL_DIRECTORY, REMOTE_DIRECTORY, args.dry_run)
        sftp.close()
    except Exception as e:  # noqa: BLE001 - report any connect/upload failure plainly
        sys.exit(f'Deploy failed: {e}')
    finally:
        if client:
            client.close()


if __name__ == '__main__':
    main()
