// Both views use the selected track, including locally supplied files.
export async function decodeTrack(blob){
  const data=await blob.arrayBuffer();
  const h=new DataView(data);
  const wav=h.byteLength>=44&&h.getUint32(0)===0x52494646&&h.getUint32(8)===0x57415645;
  const hz=wav?h.getUint32(24,true):0;
  const rate=hz>=8000&&hz<=96000?hz:48000;
  const ctx=new OfflineAudioContext(1,1,rate);
  const track=await ctx.decodeAudioData(data);
  const samples=track.getChannelData(0);
  if(track.numberOfChannels===2){
    const right=track.getChannelData(1);
    for(let i=0;i<samples.length;i++) samples[i]=(samples[i]+right[i])/2;
  }
  return {samples,duration:track.duration,hz,rate,channels:track.numberOfChannels};
}

export function peaks(input,n){
  const out=new Float32Array(n);
  const width=input.length/n;
  for(let i=0;i<n;i++){
    const end=Math.floor((i+1)*width);
    let max=0;
    for(let j=Math.floor(i*width);j<end;j++) max=Math.max(max,Math.abs(input[j]));
    out[i]=max;
  }
  return out;
}

export function drawWave(c,w,h,samples){
  const n=Math.floor(w/2.6);
  if(n<1)return;
  const wave=peaks(samples,n);
  const peak=Math.max(0.001,...wave);
  const step=w/n;
  c.lineCap='round';
  c.strokeStyle='#ff9255'; c.lineWidth=step*0.64;
  c.beginPath();
  for(let i=0;i<n;i++){
    const size=Math.max(.23,Math.pow(wave[i]/peak,.66)*(h/2-5));
    const x=(i+.5)*step;
    c.moveTo(x,h/2-size); c.lineTo(x,h/2+size);
  }
  c.stroke();
}

// Short-time Fourier transform. 512 samples, Hann window, frequency in Hz.
const N=512;
const windowing=Float32Array.from({length:N},(_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/(N-1)));
const order=Uint16Array.from({length:N},(_,i)=>parseInt(i.toString(2).padStart(9,'0').split('').reverse().join(''),2));
const twiddle=Array.from({length:N/2},(_,i)=>[Math.cos(-2*Math.PI*i/N),Math.sin(-2*Math.PI*i/N)]);
const ramp=[[23,28,33],[42,47,65],[87,69,104],[173,72,84],[252,120,50],[255,208,128],[255,251,226]];
const palette=Array.from({length:256},(_,i)=>{
  const f=i/255*(ramp.length-1), lo=Math.floor(f);
  return ramp[lo].map((v,k)=>Math.round(v+((ramp[lo+1]?.[k]??v)-v)*(f-lo)));
});
export function makeSpectrum({samples,rate}){
  const columns=Math.min(1200,Math.ceil(samples.length/48)), rows=N/2;
  const canvas=document.createElement('canvas');
  canvas.width=columns;canvas.height=rows;
  const pen=canvas.getContext('2d');
  const img=pen.createImageData(columns,rows);
  const re=new Float32Array(N),im=new Float32Array(N);
  for(let x=0;x<columns;x++){
    const from=Math.floor((x+.5)*samples.length/columns)-N/2;
    im.fill(0);
    for(let j=0;j<N;j++) re[order[j]]=(samples[j+from]||0)*windowing[j];
    for(let size=2;size<=N;size*=2){
      const half=size/2;
      for(let i=0;i<N;i+=size){
        for(let j=0;j<half;j++){
          const a=i+j,b=a+half,[cos,sin]=twiddle[j*N/size];
          const r=re[b]*cos-im[b]*sin, t=re[b]*sin+im[b]*cos;
          re[b]=re[a]-r; im[b]=im[a]-t; re[a]+=r; im[a]+=t;
        }
      }
    }
    for(let y=0;y<rows;y++){
      const k=Math.round((y/rows)*Math.min(rows-1,N*10000/rate));
      const db=10*Math.log10((re[k]*re[k]+im[k]*im[k])/(N*N/16)+1e-12);
      const color=palette[Math.round(Math.max(0,Math.min(255,(db+84)*255/84)))];
      const k0=4*((rows-1-y)*columns+x);
      img.data[k0]=color[0];img.data[k0+1]=color[1];img.data[k0+2]=color[2];img.data[k0+3]=255;
    }
  }
  pen.putImageData(img,0,0);
  return canvas;
}

export function paint(canvas,signal,spectrum){
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1);
  if(!w||!h)return;
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const c=canvas.getContext('2d');
  c.scale(dpr,dpr);
  const top=21,inner=h-top;
  if(spectrum)c.drawImage(spectrum,0,top,w,inner);
  const sec=signal.duration, gap=sec/Math.max(2,Math.floor(w/64));
  const interval=[.25,.5,1,2,3,5,10,15,30].find(v=>v>=gap)||30;
  c.font='11px Consolas, monospace';c.lineWidth=1;
  for(let n=0;n<=Math.floor(sec/interval*5);n++){
    const t=n*interval/5, x=Math.round(w*t/sec)+.5;
    const major=n%5===0;
    if(major&&x<=w-58){
      c.fillStyle='#a1aab2'; c.textAlign=n?'center':'left';
      c.fillText('0:'+String(t%1?t.toFixed(2).padStart(5,'0'):t).padStart(2,'0'),x,11);
    }
    c.strokeStyle=major?'#dce5eb24':'#dce5eb42';
    c.beginPath();c.moveTo(x,top);c.lineTo(x,major?h:top+4);c.stroke();
  }
  c.textAlign='right';c.fillStyle='#adb2ba';c.fillText(Math.abs(sec-Math.round(sec))<.005?'0:'+String(Math.round(sec)).padStart(2,'0'):sec.toFixed(1)+'s',w-1,11);
  if(!spectrum){
    c.strokeStyle='#bbc6ce21';c.beginPath();c.moveTo(0,top+inner/2);c.lineTo(w,top+inner/2);c.stroke();
    c.translate(0,top);drawWave(c,w,inner,signal.samples);
  }else{
    c.fillStyle='#fff';c.textAlign='left';
    c.fillText(Math.min(10,signal.rate/2000)+' kHz',5,top+13);
    c.fillText('0 Hz',5,h-5);
  }
}
