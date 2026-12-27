# 薄封装：真正的逻辑在 tasks.py（Windows 无 make 时直接 `python tasks.py <target>`）
# 说明：Windows 上没有 make，本文件只保证 Linux/云主机与助教环境可用。
PY := .py310/python.exe

.PHONY: setup link pull-weights demo eval eval-a009 matrix ablation serve test parity freeze clean

setup:          ## 装依赖（读 lock.txt）+ junction + 拉上游 + 拉权重
	$(PY) tasks.py setup

link:           ## 建立 third_party/E2E-VGuard/checkpoints 链接
	$(PY) tasks.py link

pull-weights:   ## 拉权重并校验 sha256
	$(PY) tasks.py pull-weights

demo:           ## 单条冒烟：保护 + 指标
	$(PY) tasks.py demo

eval:           ## EXP=paper_table|ablation|matrix MANIFEST=... LIMIT=3
	$(PY) tasks.py eval --exp $(or $(EXP),paper_table) \
		--manifest $(or $(MANIFEST),libritts_4to8s_n20) --limit $(or $(LIMIT),0)

eval-a009:      ## a009：MANIFEST=librispeech_train100_spk4014_n100 TRAIN=70 TEST=30
	$(PY) tasks.py eval-a009 --manifest $(or $(MANIFEST),librispeech_train100_spk4014_n100) \
		--train $(or $(TRAIN),70) --limit $(or $(TEST),30)

matrix:         ## 加分项 L2：信道矩阵
	$(PY) tasks.py matrix --limit $(or $(LIMIT),3)

ablation:       ## Table 4 的不可感知性列
	$(PY) tasks.py ablation --limit $(or $(LIMIT),2)

serve:          ## 起服务（含前端）
	$(PY) tasks.py serve --port $(or $(PORT),8000)

test:           ## 单测
	$(PY) tasks.py test

parity:         ## 与冻结基线比容差
	$(PY) tasks.py parity

freeze:         ## RUN=results/runs/xxx 冻结为基线
	$(PY) tasks.py freeze --run $(RUN)

clean:          ## 清理生成物（Windows 也能跑）
	$(PY) -c "import shutil,glob,os; [shutil.rmtree(p,ignore_errors=True) for p in glob.glob('results/web/*')+['__pycache__']+glob.glob('src/**/__pycache__',recursive=True)+['tests/__pycache__']]"
