from fastapi.testclient import TestClient
import server as s
from pathlib import Path
import json, secrets
from unittest.mock import patch
def mock(cmd,*args,**kwargs):
    if cmd=='status':return "KernelWorkerStatus.COMPLETE"
    folder=Path(args[args.index('-p')+1])
    if cmd=="pull":
        (folder/'kernel-metadata.json').write_text(json.dumps({"id":s.KERNEL,"code_file":"n.ipynb"}))
        (folder/'n.ipynb').write_text(json.dumps({"cells":[{"cell_type":"code","source":"H3_JOB = {}"}]}))
    if cmd=="push":
        src=json.loads((folder/'n.ipynb').read_text())["cells"][0]["source"]
        compile(src,"worker","exec")
        return "Kernel version 2 successfully pushed"
    if cmd=="output":
        assert args[0].endswith('/2')
        (folder/'result.json').write_text('{"status":"completed","video":"h3_test.mp4"}')
        (folder/'h3_test.mp4').write_bytes(b"test")
with patch.object(s,'KEY',secrets.token_hex(32)),patch.object(s,'cli',mock):
    c=TestClient(s.app)
    body={"prompt":"বাংলা ' test\nhello"}
    assert c.post('/jobs',json=body).status_code==401
    c.headers.update({"Authorization":"Bearer "+s.KEY})
    assert c.post('/jobs',json={"prompt":" "}).status_code==422
    r=c.post('/jobs',json=body)
    assert r.status_code==202,r.text
    url=r.json()['status_url']
    assert c.get(url+'x').status_code==404
    assert c.get(url).json()['status']=='completed'
    assert c.get(url+'/video').content==b'test'
    print("6 mock checks passed")
choices=c.get('/options').json()
assert choices['seconds']['choices']==[3,5,8,10,12,15]
assert choices['resolution']['choices']==[360,480,540,720]
assert choices['aspect']['default']=='9:16'
print("Options verified")
