import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { AudioLines, Fingerprint, LayoutGrid, ArrowLeft } from 'lucide-react';
import CatalogPage from './pages/CatalogPage.jsx';
import MethodPage from './pages/MethodPage.jsx';
import ConnectPage from './pages/ConnectPage.jsx';
import GuidePage from './pages/GuidePage.jsx';
import { loadCatalog, readLocalMethods } from './lib/catalog.js';
import Studio from './studio/Studio.jsx';
import { WATERMARK, PRIVACY } from './studio/model.js';
import './styles.css';
import './readability.css';
import './studio/studio.css';

const entries = [
  [WATERMARK, '音频水印', AudioLines],
  [PRIVACY, '说话人量化', Fingerprint]
];
function Topbar({ current, courses, auxiliary }) {
  return <header className="mast"><div className="rail mast-inner">
    <a className="studio-logo" href="#/" aria-label="语音实验台首页">
      <svg viewBox="0 0 38 34" aria-hidden="true" strokeWidth="3.8" strokeLinecap="round" fill="none">
        <path stroke="currentColor" d="M2 14v6m6-13v20m6-24v28"/>
        <path stroke="#ea521b" d="M20 12v10m6-16v22m6-16v10"/>
      </svg>语音实验台
    </a>
    <nav aria-label="实验项目">{entries.map(([id,title,Icon])=>courses.some(m=>m.id===id) &&
      <a key={id} href={'#/methods/'+id} aria-current={current===id?'page':undefined}><Icon size={18}/>{title}</a>)}</nav>
    <div className="mast-tools"><a href="#/catalog" aria-current={auxiliary?'page':undefined}><LayoutGrid size={17}/>方法库</a></div>
  </div></header>;
}

function App() {
  const [route,setRoute]=useState(location.hash.slice(1)||'/');
  const [builtins,setBuiltins]=useState([]);
  const [local,setLocal]=useState(readLocalMethods);
  const [loading,setLoading]=useState(true);
  const [error,setError]=useState('');
  const [warnings,setWarnings]=useState([]);
  const refresh=()=>setLocal(readLocalMethods());
  useEffect(()=>{
    const move=()=>{ setRoute(location.hash.slice(1)||'/'); window.scrollTo({top:0,behavior:'instant'}); };
    addEventListener('hashchange',move); addEventListener('storage',refresh);
    return ()=>{ removeEventListener('hashchange',move);removeEventListener('storage',refresh); };
  },[]);
  useEffect(()=>{
    const c=new AbortController();
    loadCatalog(c.signal).then(data=>{setBuiltins(data.methods);setWarnings(data.warnings);})
      .catch(e=>{if(!c.signal.aborted)setError(e.message);})
      .finally(()=>{if(!c.signal.aborted)setLoading(false);});
    return ()=>c.abort();
  },[]);
  const methods=[...builtins,...local.filter(m=>!builtins.some(b=>b.id===m.id)).map(m=>({...m,local:true}))];
  const courses=entries.flatMap(([id])=>builtins.filter(m=>m.id===id));
  const match=route.match(/^\/methods\/([a-z0-9_]+)$/);
  const method=route==='/'?courses[0]:match&&methods.find(m=>m.id===match[1]);
  const studio=!!method && courses.includes(method);
  const catalog=route==='/catalog'||(route==='/'&&!method);
  useEffect(()=>{document.title=(method?.title || (route==='/'?'语音实验台':catalog?'方法库':'算法研究平台'))+' · 语音实验台';},[method,route]);
  return <>
    <a href="#content" className="skip-view" onClick={e=>{e.preventDefault();document.getElementById('content').focus();}}>进入工作区</a>
    <Topbar current={method?.id} courses={courses} auxiliary={!studio&&!loading}/>
    <main id="content" className={'rail '+(studio?'studio-page':'other-page')} tabIndex="-1">
      {!!warnings.length && <div className="notice" role="alert">无法载入部分方法 {warnings.join('、')}</div>}
      {loading?<div className="studio-wait" role="status">载入实验台…</div>:
       error?<div role="alert" className="notice error">{error}<button onClick={()=>location.reload()}>重试</button></div>:
       studio?<Studio method={method} key={method.id}/>:
       catalog?<CatalogPage methods={methods}/>:
       route==='/guide'?<GuidePage/>:route==='/connect'?<ConnectPage builtins={builtins} onChange={refresh}/>:
       method?<MethodPage key={method.id} method={method} onChange={refresh}/>:
       <div className="empty_state"><h1>未找到该方法</h1><a className="button secondary" href="#/catalog"><ArrowLeft size={16}/>返回方法库</a></div>}
    </main>
  </>;
}
createRoot(document.getElementById('root')).render(<App />);
