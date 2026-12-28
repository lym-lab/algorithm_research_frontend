"""Course HTTP adapter. Single-process local development only."""
import json,base64,secrets,time
from threading import Lock
from io import BytesIO
from flask import request,jsonify,send_file


def attach(app, process, diagnose, protect, samples):
    cache={}
    mutex=Lock()
    origins={f'http://{h}:{p}' for h in ('localhost','127.0.0.1') for p in (5173,4173)}

    @app.after_request
    def local_origin(response):
        if request.path.startswith('/course/'):
            response.headers['Cache-Control']='no-store'
            origin=request.headers.get('Origin')
            if origin in origins:
                response.headers['Access-Control-Allow-Origin']=origin
                response.headers['Access-Control-Allow-Methods']='GET, POST, OPTIONS'
                response.headers['Access-Control-Allow-Headers']='Content-Type'
                response.headers['Access-Control-Expose-Headers']='Content-Disposition'
                response.vary.add('Origin')
        return response

    @app.get('/course/files/<key>/<name>')
    def artifact(key,name):
        with mutex:
            entry=cache.get(key)
            if not entry or entry[0]<=time.monotonic() or name not in entry[1]:
                return jsonify(error='结果不存在或已过期。'),404
            data=entry[1][name]
        return send_file(BytesIO(data),download_name=name,mimetype='audio/wav' if name.endswith('.wav') else 'application/json')

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error='请求体过大，请按方法说明缩小 WAV 文件。'),413

    @app.errorhandler(500)
    def failed(error):
        if not request.path.startswith('/course/'): return error
        return jsonify(error='模型处理失败，请检查服务终端和模型文件。'),500

    @app.post('/course/process')
    def submit():
        if request.mimetype!='multipart/form-data':
            return jsonify(error='请使用 multipart/form-data 上传 WAV。'),415
        if (set(request.form)!={'method_id','parameters'} or set(request.files)!={'audio'}
                or len(request.files.getlist('audio'))!=1
                or any(len(request.form.getlist(k))!=1 for k in request.form)):
            return jsonify(error='需要且仅需各一份 method_id、parameters 和 audio。'),400
        method=request.form.get('method_id')
        if method not in ('local_silentcipher','local_mimic_blocker','local_safespeech'): return jsonify(error='方法 ID 未登记。'),400
        f=request.files.get('audio')
        if not f: return jsonify(error='请上传 WAV 文件。'),400
        try:
            params=json.loads(request.form.get('parameters',''))
        except ValueError:
            return jsonify(error='parameters 必须是合法的 JSON 对象。'),400
        limit=1 if method=='local_safespeech' else 7
        f.stream.seek(0,2)
        if f.stream.tell()>limit*1024*1024:
            return jsonify(error=f'该方法仅接受不超过 {limit} MB 的文件。'),413
        f.stream.seek(0)
        if method=='local_safespeech':
            # Course selects send strings; retain exact integer support for older clients.
            steps=params.get('steps') if isinstance(params,dict) else None
            if type(steps) not in (int,str) or str(steps) not in ('1','10') or set(params)!={'steps'}:
                return jsonify(error='请选择 1 或 10 步。'),400
            raw=f.read()
            choices=samples()
            for key,item in choices.items():
                if item['path'].read_bytes()==raw:
                    if key!='single' and str(steps)!='1':
                        return jsonify(error='仅默认短句支持 10 步，其他标注样例请选择 1 步。'),400
                    return publish(protect(key,str(steps)),protection=True)
            if len(choices)<2:
                return jsonify(error='服务端标注样例或特征不齐，请检查短句和长句准备步骤。'),503
            return jsonify(error='未匹配标注。请载入服务端已登记的原始 WAV，不能裁剪、转码或用处理结果替代原音。'),422
        if method=='local_mimic_blocker':
            if not isinstance(params,dict) or set(params)!={'variant'} or params['variant'] not in ('wavlm','hubert'):
                return jsonify(error='请选择 WavLM 或 HuBERT 生成器。'),400
            return publish(diagnose(params['variant'],f,course=True),diagnostic=True)
        try:
            if not isinstance(params,dict) or set(params)-{'action','message'}: raise ValueError
            action=params.get('action')
            if action not in ('encode','decode'): raise ValueError
            msg=None
            if 'message' in params and (not isinstance(params['message'],str) or len(params['message'])>19): raise ValueError
            if action=='encode':
                if not isinstance(params.get('message'),str): raise ValueError
                msg=list(map(int,params['message'].split()))
                if len(msg)!=5 or not all(0<=v<=255 for v in msg): raise ValueError
        except ValueError:
            return jsonify(error='请检查操作类型和五个字节的消息参数。'),400
        return publish(process(action,msg,f))

    def publish(response,diagnostic=False,protection=False):
        result=app.make_response(response)
        if result.status_code!=200: return result
        report=result.get_json();report.pop('waves',None)
        audio=report.pop('audio',None)
        message='处理完成，请查看检测结果。'
        if diagnostic:
            if not audio: return jsonify(error='生成器没有返回处理音频。'),500
            message='模型处理完成，输出可能含较大直流偏移和削波。请低音量试听，饱和比例不是防护成功率。'
            if report.get('constant') or report.get('near_constant'):
                message='本次扰动接近常量。'+message
            report['scope']=message
        files={};artifacts=[];key=secrets.token_hex(16)
        def add(kind,name,label,data):
            files[name]=data
            artifacts.append(dict(kind=kind,label=label,filename=name,url=f'/course/files/{key}/{name}'))
        if diagnostic:
            add('audio','processed.wav','模型处理音频（低音量试听）',base64.b64decode(audio,validate=True))
        elif protection:
            report['scope']='已标注样本的逐次优化结果，未验证下游防护效果。'
            add('audio','protected.wav','处理后音频',base64.b64decode(audio))
        elif audio: add('audio','marked.wav','水印音频',base64.b64decode(audio))
        add('json','report.json','检测结果',json.dumps(report,allow_nan=False).encode())
        with mutex:
            now=time.monotonic()
            for old in list(cache):
                if cache[old][0]<=now: cache.pop(old)
            while len(cache)>=12: cache.pop(next(iter(cache)))
            cache[key]=(now+600,files)
        return jsonify(message=message,artifacts=artifacts)
