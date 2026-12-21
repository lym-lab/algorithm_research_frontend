```mermaid
flowchart TD

A[秘密音频] --分帧,DCT--> B[每帧72个系数]

C[载体语音] --分帧,Logistic选帧,二级DWT--> D["128个近似系数<br>(即8个4*4矩阵)"]

E[嵌入后的奇异值矩阵]

B--分别嵌入8个奇异值矩阵-->E
D--SVD-->E

E--逆SVD,逆DWT-->F((嵌入后语音))

E-->G((辅助信息))
```

```mermaid
flowchart TD
A((嵌入后语音)) --同样的Logistic选帧,二级DWT--> B["128个近似系数<br>(即8个4*4矩阵)"]
C((辅助信息))

D[按顺序得到72个系数]

B--SVD-->D
C-->D

D--逆DCT-->E[恢复的秘密音频]
```