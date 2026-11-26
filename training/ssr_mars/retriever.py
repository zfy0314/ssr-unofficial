"""GPU FAISS and E5 retrieval service."""
import argparse, json, mmap
from pathlib import Path
from .runtime import event, phase, serve

def retriever_main(config, run):
    import faiss, numpy as np, torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    wiki = Path(config['wiki'])
    with phase('retriever_load'):
        resources = faiss.StandardGpuResources()
        resources.setTempMemory(256*2**20)
        options = faiss.GpuClonerOptions()
        options.useFloat16 = True
        cpu_index = faiss.read_index(str(wiki/'e5_Flat.index'))
        index = faiss.index_cpu_to_gpu(resources,0,cpu_index,options)
        del cpu_index
        tokenizer = AutoTokenizer.from_pretrained(config['e5_model'],local_files_only=True)
        model = AutoModel.from_pretrained(config['e5_model'],local_files_only=True,
            torch_dtype=getattr(torch,config.get('retriever_dtype','float16'))).eval().cuda()
        docfile = open(wiki/'formatted_wiki.jsonl','rb')
        docs = mmap.mmap(docfile.fileno(),0,access=mmap.ACCESS_READ)
        offsets_path = Path(config['root'])/'cache/wiki-offsets.npy'
        if not offsets_path.exists():
            from array import array
            offsets = array('Q',[0])
            while docs.readline():
                offsets.append(docs.tell())
            assert len(offsets)-1==index.ntotal
            np.save(offsets_path,np.asarray(offsets,dtype=np.uint64))
        offsets = np.load(offsets_path,mmap_mode='r')
        assert len(offsets)-1==index.ntotal
        event('index_loaded', ntotal=index.ntotal, d=index.d, gpu=0, fp16=True, faiss=faiss.__version__)
    def handle(req):
        torch.cuda.set_device(0)
        with phase('wiki_retrieval', query=req['query']):
            inputs = tokenizer(['query: '+req['query']], return_tensors='pt',padding=True,truncation=True,max_length=config.get('retriever_max_length',256)).to('cuda')
            with torch.inference_mode():
                hidden=model(**inputs).last_hidden_state
                mask=inputs['attention_mask'].unsqueeze(-1)
                pooled=(hidden*mask).sum(1)/mask.sum(1)
                vectors=torch.nn.functional.normalize(pooled,p=2,dim=1).float().cpu().numpy()
            scores, ids=index.search(vectors,req.get('topk',3))
            results=[]
            for score, docid in zip(scores[0],ids[0]):
                assert docid>=0
                doc=json.loads(docs[int(offsets[docid]):int(offsets[docid+1])])
                content=doc['contents']
                title=content.split('\n',1)[0]
                if not title.strip():
                    title=f'Document {len(results)+1}'
                results.append(dict(doc_id=len(results)+1,wiki_id=str(doc['id']),title=title,content=content,score=float(score)))
            return results
    serve(run,'retriever',handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    retriever_main(json.loads(Path(args.config).read_text()), args.run)


if __name__ == '__main__':
    main()
