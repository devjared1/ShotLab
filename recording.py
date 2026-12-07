"""Correct constant-rate AVI playback using measured host timestamps; preserve raw AVI."""
import csv, struct
from pathlib import Path

def finalize_recording(path):
    path=Path(path)
    try:
        with path.with_suffix('.csv').open() as f: ts=[float(r['host_monotonic_seconds']) for r in csv.DictReader(f)]
        if len(ts)<2 or ts[-1]<=ts[0]:return 'Recording saved; insufficient timestamps for timing correction.'
        fps=(len(ts)-1)/(ts[-1]-ts[0]); corrected=path.with_name(path.stem+'_timed.avi')
        # Copy MJPEG AVI and patch standard AVI main and video stream headers, without re-encoding.
        import shutil
        shutil.copyfile(path,corrected)
        with corrected.open('r+b') as f:
            head=f.read(65536); a=head.find(b'avih'); b=head.find(b'strh')
            if a<0 or b<0 or head[b+8:b+12]!=b'vids':raise ValueError('Unsupported AVI headers')
            f.seek(a+8);f.write(struct.pack('<I',round(1e6/fps)))
            f.seek(b+8+20);f.write(struct.pack('<II',1000000,round(fps*1000000)))
        return f'Recording saved: {corrected.name}, {fps:.2f} FPS; original retained.'
    except Exception as e:return f'Original recording retained; timing correction failed: {e}'
