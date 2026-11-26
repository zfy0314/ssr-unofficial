"""Sample scheduler KV occupancy, not reserved CUDA bytes or prompt estimates."""
import dataclasses
import json
import threading
import time
from pathlib import Path
import urllib.request


@dataclasses.dataclass
class SchedulerSample:
    num_used_tokens: float
    token_usage: float
    num_running_reqs: float
    num_waiting_reqs: float
    max_total_num_tokens: float


def parse_scheduler_metrics(payload):
    """Read scheduler gauges while keeping distinct scheduler label sets separate."""
    from prometheus_client.parser import text_string_to_metric_families
    fields = {field.name for field in dataclasses.fields(SchedulerSample)}
    rows = {}
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            name = sample.name.removeprefix('sglang:')
            if name == 'num_queue_reqs':
                name = 'num_waiting_reqs'
            if name in fields:
                key = tuple(sorted(sample.labels.items()))
                rows.setdefault(key, {})[name] = sample.value
    if not rows or any(set(row) != fields for row in rows.values()):
        raise ValueError('Scheduler gauges are not ready or incomplete')
    return [SchedulerSample(**row) for row in rows.values()]


class HTTPMetricsBridge:
    def __init__(self, url):
        self.url = url.rstrip('/')+'/metrics'

    def loads(self):
        with urllib.request.urlopen(self.url, timeout=10) as response:
            return parse_scheduler_metrics(response.read().decode())


class TokenBudgetSampler:
    def __init__(self,bridge,run,role,interval=2.):
        self.bridge,self.path=bridge,Path(run)/(role+'-kv-samples.jsonl')
        self.interval=interval
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.sample,daemon=True)
        self.thread.start()

    def sample(self):
        with self.path.open('a') as stream:
            while not self.stop.is_set():
                start=time.perf_counter()
                try:
                    samples=self.bridge.loads()
                    value=dict(time=time.time(),schedulers=[dataclasses.asdict(x) for x in samples])
                except Exception as error:
                    value=dict(time=time.time(),error=repr(error))
                value['sample_seconds']=time.perf_counter()-start
                stream.write(json.dumps(value)+'\n');stream.flush()
                self.stop.wait(self.interval)

    def close(self):
        self.stop.set();self.thread.join(timeout=35)


def budget_metrics(run,role,since):
    path=Path(run)/(role+'-kv-samples.jsonl')
    if not path.exists():return {}
    rows=[];errors=0
    for line in path.read_text().splitlines():
        try:sample=json.loads(line)
        except json.JSONDecodeError:continue
        if sample['time']<since:continue
        errors+=int('error' in sample)
        rows.extend(sample.get('schedulers',[]))
    out={f'{role}/kv/samples':len(rows),f'{role}/kv/sample_errors':errors}
    for key in ('num_used_tokens','token_usage','num_running_reqs','num_waiting_reqs','max_total_num_tokens'):
        values=[x[key] for x in rows]
        if values:
            out[f'{role}/kv/{key}_max']=max(values)
            out[f'{role}/kv/{key}_mean']=sum(values)/len(values)
    busy=[x['token_usage'] for x in rows if x['num_running_reqs']>0]
    if busy:
        busy.sort()
        out[f'{role}/kv/busy_samples']=len(busy)
        out[f'{role}/kv/busy_token_usage_mean']=sum(busy)/len(busy)
        out[f'{role}/kv/busy_token_usage_p95']=busy[min(len(busy)-1,int(.95*len(busy)))]
    return out
