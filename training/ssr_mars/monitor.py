"""GPU process ownership, utilization, and memory telemetry."""
import json, subprocess, threading, time

def gpu_process_rows(raw,ownership):
    """Keep valid device rows when unrelated devices report unavailable metrics."""
    rows,unavailable=[],[]
    for line in raw.splitlines():
        try:
            uuid,pid,mib=[x.strip() for x in line.split(',')]
            rows.append(dict(uuid=uuid,pid=int(pid),mib=int(mib),role=ownership.get(int(pid),'other')))
        except ValueError:
            unavailable.append(line)
    return rows,unavailable


def optional_gpu_number(value):
    try:return float(value)
    except ValueError:return None


class Monitor:
    def __init__(self,run,processes):
        self.run,self.processes=run,processes
        self.lock=threading.Lock()
        self.peaks={}
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.sample,daemon=True)
        self.thread.start()
    def sample(self):
        import psutil
        with open(self.run/'gpu-samples.jsonl','a') as f:
            while not self.stop.is_set():
                try:
                    ownership={}
                    for role,p in list(self.processes.items()):
                        if p.poll() is None:
                            parent=psutil.Process(p.pid)
                            for child in [parent]+parent.children(recursive=True):
                                ownership[child.pid]=role
                    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
                    rows,unavailable=gpu_process_rows(raw,ownership)
                    totals={}
                    for row in rows:
                        if row['role']!='other':
                            totals[row['uuid']]=totals.get(row['uuid'],0)+row['mib']
                    with self.lock:
                        for uuid,mib in totals.items():
                            self.peaks[uuid]=max(self.peaks.get(uuid,0),mib)
                    gpu_raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,utilization.memory,power.draw',
                        '--format=csv,noheader,nounits'],text=True,timeout=10)
                    devices=[]
                    for line in gpu_raw.splitlines():
                        uuid,compute,memory,power=[x.strip() for x in line.split(',')]
                        if uuid in totals:
                            devices.append(dict(uuid=uuid,utilization_gpu=optional_gpu_number(compute),
                                utilization_memory=optional_gpu_number(memory),power_watts=optional_gpu_number(power)))
                    f.write(json.dumps(dict(time=time.time(),processes=rows,devices=devices,unavailable_process_rows=unavailable))+'\n')
                except Exception as e:
                    f.write(json.dumps(dict(time=time.time(),error=repr(e)))+'\n')
                f.flush()
                self.stop.wait(.5)
    def metrics(self, gpus):
        with self.lock:
            output={}
            for role,devices in gpus.items():
                devices=devices if isinstance(devices,list) else [devices]
                values=[self.peaks.get(uuid,0)/1024 for uuid in devices]
                output[f'gpu/{role}/run_peak_gib']=max(values)
                if len(devices)>1:
                    output.update({f'gpu/{role}/rank_{i}/device_run_peak_gib':v for i,v in enumerate(values)})
            return output
    def close(self):
        self.stop.set()
        self.thread.join()
