from app import app, METHOD
import json,io
from pathlib import Path
folder=Path(__file__).resolve().parents[2]/'public/samples'/METHOD
client=app.test_client()
def call(mode):
    return client.post('/process',data=dict(method_id=METHOD,parameters=json.dumps(dict(mode=mode,seed=42)),input_file=(io.BytesIO((folder/'input.wav').read_bytes()),'input.wav')),headers={'Origin':'http://127.0.0.1:5173'})
assert call('bad').status_code==400
for mode in ['raw','private','no_id','single']:
    r=call(mode)
    assert r.status_code==200 and 'Access-Control-Allow-Origin' in r.headers
    data=client.get(r.json['artifacts'][0]['url']).json
    print(mode,data[mode]['digit'])
Path('test_results').mkdir(exist_ok=True)
Path('test_results/report.json').write_text(json.dumps(data,indent=2))
