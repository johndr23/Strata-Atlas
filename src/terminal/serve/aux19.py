"""Private Pixtral subprocess. Only Control can supply decoded local image paths."""
import os, subprocess, threading, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from serve.nemochonk_images import file_grid

GPU = os.environ.get('ATLAS_AUX_UUID', '')
PACK = Path(os.environ.get('ATLAS_VISION_PACK', ''))
EXE = Path(os.environ.get('ATLAS_VISION_EXE', ''))

_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pixtral')
_proc = None
_retry = 0

def available():
    try:
        if not (GPU.startswith('GPU-') and PACK.is_file() and EXE.is_file()):
            return False
        st=PACK.stat()
        return (time.monotonic() >= _retry and os.access(EXE,os.X_OK) and
                (st.st_size,st.st_ino,st.st_mtime_ns)==PACK_STAT and
                any(GPU in f.read_text().split() for f in Path('/proc/driver/nvidia/gpus').glob('*/information')))
    except OSError:
        return False

def _read(paths, cancel, fd):
    global _proc, _retry
    if not available():
        raise ValueError('Pixtral na AUX je nedostupný.')
    env={'CUDA_VISIBLE_DEVICES':GPU, 'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
         'LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH', ''),
         'PATH':'/usr/bin:/bin','HOME':str(Path.home())}
    try:
        cold=_proc is None or _proc.poll() is not None
        if cold:
            _proc=subprocess.Popen([EXE,PACK],stdin=-1,stdout=-1,stderr=subprocess.DEVNULL,env=env)
        p=_proc
        timer=threading.Timer(90,p.kill)
        timer.start()
        try:
            if cold and p.stdout.readline(128).split()[:2]!=[b'READY',GPU.encode()]:
                raise OSError('AUX startup')
            rows=0
            for path in paths:
                if cancel.is_set():
                    raise ValueError('Cancelled image request')
                if any(c in os.fsencode(path) for c in (b'\n', b'\r')):
                    raise ValueError('Invalid image path')
                h,w=file_grid(path)
                p.stdin.write(os.fsencode(path)+b'\n')
                p.stdin.flush()
                head=p.stdout.readline(128).split()
                if head==[b'INVALID']:
                    raise ValueError('Nečitelný obrázek')
                if len(head)!=5 or head[:3]!=[b'OK',str(h).encode(),str(w).encode()]:
                    raise OSError('Pixtral grid mismatch')
                size=h*w*6144
                block=p.stdout.read(size)
                if len(block)!=size or os.write(fd,block)!=size:
                    raise OSError('Incomplete BF16 rows')
                rows+=h*w
            return rows
        finally:
            timer.cancel()
    except (OSError,subprocess.SubprocessError):
        _retry=time.monotonic()+15
        if _proc is not None:
            _proc.kill()
            _proc.wait()
            _proc=None
        raise ValueError('Pixtral na EVGA AUX je nedostupný, text je dostupný.') from None

def encode(paths,ids,cancel):
    if not 1<=len(paths)<=16:
        raise ValueError('Počet obrázků musí být 1 až 16.')
    fd=os.memfd_create('atlas19',os.MFD_CLOEXEC)
    try:
        rows=_worker.submit(_read,paths,cancel,fd).result()
        if ids.count(10)!=rows:
            raise ValueError('Nesouhlasí počet obrazových řádků.')
        return fd,rows
    except BaseException:
        os.close(fd)
        raise
def _pack_stat():
    try:
        st = PACK.stat()
        return (st.st_size, st.st_ino, st.st_mtime_ns)
    except OSError:
        return None

PACK_STAT = _pack_stat()
