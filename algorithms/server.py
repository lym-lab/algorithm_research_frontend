"""Loopback HTTP adapter for the course frontend. Run one worker per deployment."""
import argparse
import asyncio
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager, suppress
from urllib.parse import urlsplit

import torch
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from importlib import import_module
from audio_io import HERE, read

ROOT=HERE.parent
METHODS=('a054_dear', 'a014_audiomarknet')
MIME={"audio":"audio/wav","json":"application/json","image":"image/png"}
LIMIT=12*1024**2
MAX_REQUEST=LIMIT+64*1024
PERMITTED={"audio/wav","audio/wave","audio/x-wav","audio/flac","audio/x-flac"}
DEFAULT_ORIGINS=[f"http://{h}:{p}" for h in ("localhost","127.0.0.1") for p in (5173,4173,8765)]


def error(message,status):
    return JSONResponse({"error":message},status_code=status)


class Results:
    """Keep related files together. Called exclusively from the event loop."""
    def __init__(self,budget=128*1024**2,ttl=900):
        self.budget=budget
        self.ttl=ttl
        self.jobs={}

    def prune(self):
        now=time.monotonic()
        for token,(deadline,_,_) in list(self.jobs.items()):
            if now>=deadline:
                del self.jobs[token]

    def put(self,files):
        self.prune()
        size=sum(len(data) for _,_,_,data in files)
        if size>self.budget:
            raise ValueError("输出过大，请缩短音频。")
        while sum(n for _,n,_ in self.jobs.values())+size>self.budget:
            del self.jobs[next(iter(self.jobs))]
        token=secrets.token_urlsafe(24)
        self.jobs[token]=(time.monotonic()+self.ttl,size,
                          {name:(MIME[kind],data) for kind,_,name,data in files})
        return [dict(kind=k,label=label,filename=name,url=f"files/{token}/{name}")
                for k,label,name,_ in files]

    async def get(self,request):
        self.prune()
        key=request.path_params
        job=self.jobs.get(key["token"])
        entry=job[2].get(key["name"]) if job else None
        if not entry:
            return error("结果已失效，请重新处理。",404)
        mime,data=entry
        return Response(data,media_type=mime,headers={"Cache-Control":"no-store",
                        "X-Content-Type-Options":"nosniff"})


def parameters(schema,raw):
    if not isinstance(raw,str) or len(raw)>4096:
        raise ValueError("parameters 必须是 JSON 字符串。")
    try:
        params=json.loads(raw)
    except (ValueError,RecursionError):
        raise ValueError("参数 JSON 无法解析。") from None
    fields={p["name"]:p for p in schema["parameters"]}
    if not isinstance(params,dict) or set(params)-fields.keys():
        raise ValueError("参数对象含未知字段或格式错误。")
    for name,spec in fields.items():
        if name not in params and not spec.get("required"):
            continue
        v=params.get(name)
        if not isinstance(v,str) or len(v)>spec.get("max_length",80):
            raise ValueError(f"请检查{spec['label']}。")
        if spec["type"]=="select" and v not in {o["value"] for o in spec["options"]}:
            raise ValueError(f"{spec['label']}选项无效。")
    return params


def run(method,data,p):
    x,rate=read(data)
    msg,files,report=import_module(method).process(x,rate,p)
    report.update(method_id=method,parameters=p,seconds=round(len(x)/rate,4))
    files.append(("json","实验报告","report.json",json.dumps(report,indent=2,ensure_ascii=False,
                 allow_nan=False).encode("utf8")))
    return msg,files


def create_app(enabled,base,origins,serve=True):
    schemas={name:json.loads((ROOT/"public/methods"/(name+".json")).read_text("utf8"))
             for name in enabled}
    for schema in schemas.values():
        schema["adapter"]["endpoint"]=base+"/process"
    results=Results()
    lock=asyncio.Lock()

    async def health(request):
        return JSONResponse({"methods":list(schemas),"busy":lock.locked(),"ttl_seconds":results.ttl})

    async def process(request: Request):
        if request.headers.get("origin") not in (None,*origins):
            return error("该前端来源尚未获准调用。",403)
        if request.headers.get("content-type","").split(";")[0].lower()!="multipart/form-data":
            return error("请使用 multipart/form-data 上传。",415)
        length=request.headers.get("content-length","")
        if not length.isdigit() or len(length)>10:
            return error("需要有效的请求长度。",411)
        if int(length)>MAX_REQUEST:
            return error("文件限制为 12 MiB。",413)
        if lock.locked():
            return error("正在处理另一条音频，请稍后再试。",503)
        async with lock:
            try:
                async with asyncio.timeout(90):
                    async with request.form(max_files=1,max_fields=2,max_part_size=8192) as form:
                        if len(form.multi_items())!=3 or set(form)!={"method_id","parameters","audio"}:
                            return error("需要 method_id、parameters 和一个 audio 文件。",400)
                        key=form["method_id"]
                        if not isinstance(key,str) or key not in schemas:
                            return error("该方法未启用。",404)
                        p=parameters(schemas[key],form["parameters"])
                        file=form["audio"]
                        if isinstance(file,str) or file.content_type not in PERMITTED:
                            return error("请上传 WAV 或 FLAC 音频。",415)
                        data=await file.read(LIMIT+1)
                        if len(data)>LIMIT:
                            return error("文件限制为 12 MiB。",413)
                msg,files=await run_in_threadpool(run,key,data,p)
                return JSONResponse(dict(message=msg,artifacts=results.put(files)))
            except TimeoutError:
                return error("上传超时，请重试。",408)
            except (HTTPException,ValueError) as exc:
                return error(str(exc) if isinstance(exc,ValueError) else "上传表单解析失败。",422)
            except FileNotFoundError:
                return error("缺少本方法的权重或作者源码，参见 README。",503)
            except Exception:
                logging.exception("Inference failed")
                return error("推理失败，请检查模型版本或联系维护者。",500)

    async def catalog(request):
        files=json.loads((ROOT/"public/methods/index.json").read_text("utf8"))
        return JSONResponse([n for n in files if n[:-5] not in METHODS or n[:-5] in schemas])

    async def cleaner():
        while True:
            await asyncio.sleep(30)
            results.prune()

    @asynccontextmanager
    async def lifespan(app):
        task=asyncio.create_task(cleaner())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    routes=[Route("/health",health),Route("/process",process,methods=["POST"]),
            Route("/files/{token}/{name}",results.get),Route("/methods/index.json",catalog)]
    # Keep built-ins served by Vite, override only our two manifests on the production host.
    for key in METHODS:
        async def entry(request,method=key):
            return JSONResponse(schemas[method],headers={"Cache-Control":"no-store"}) if method in schemas else error("未启用此方法。",404)
        routes.append(Route("/methods/"+key+".json",entry))
    if serve and (ROOT/"dist/index.html").is_file():
        routes.append(Mount("/",StaticFiles(directory=ROOT/"dist",html=True)))
    app=Starlette(routes=routes,lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=["GET","POST","HEAD"],
                       allow_headers=["Content-Type"],allow_credentials=False)
    return app


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--only",choices=["a014","a054","both"],default="both")
    parser.add_argument("--public-base",help="HTTPS origin without trailing path")
    parser.add_argument("--allow-origin",action="append",default=[])
    args=parser.parse_args()
    base=(args.public_base or f"http://127.0.0.1:{args.port}").rstrip("/")
    url=urlsplit(base)
    if url.path or url.query or url.fragment or url.username or url.password or not url.hostname or (
            args.public_base and url.scheme!="https"):
        parser.error("--public-base 需为完整 HTTPS 站点源地址")
    enabled=[name for name in METHODS if args.only=="both" or name.startswith(args.only)]
    torch.set_num_threads(3)
    app=create_app(enabled,base,[*DEFAULT_ORIGINS,base,*args.allow_origin])
    uvicorn.run(app,host="127.0.0.1",port=args.port,access_log=False)
