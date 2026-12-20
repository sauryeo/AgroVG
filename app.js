'use strict';
const {board, stats, cases, sources} = window.AGROVG;
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const icons = {
  pause:'<rect x="5" y="4" width="5" height="16" rx="1"/><rect x="14" y="4" width="5" height="16" rx="1"/>',
  play:'<path d="M6 4a1 1 0 0 1 1.5-.86l13 8a1 1 0 0 1 0 1.72l-13 8A1 1 0 0 1 6 20Z"/>',
  menu:'<path d="M3 6h18M3 12h18M3 18h18"/>',
  close:'<path d="m5 5 14 14M19 5 5 19"/>',
  arxiv:'<path d="m5 4 14 16M6 20 18 4" stroke-width="2.5"/><path d="m3 2 6 13M21 22l-6-13" stroke-width="1.25"/>',
  database:'<ellipse cx="12" cy="5.5" rx="8.5" ry="3.5"/><path d="M3.5 5.5v13c0 4.6 17 4.6 17 0v-13M3.5 12c0 4.6 17 4.6 17 0"/>',
  github:'<path fill="currentColor" stroke="none" d="M12 .75a11.5 11.5 0 0 0-3.63 22.41c.58.1.79-.25.79-.56v-2.14c-3.21.7-3.89-1.36-3.89-1.36-.53-1.33-1.29-1.68-1.29-1.68-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.54-2.56-.29-5.25-1.28-5.25-5.71 0-1.27.45-2.3 1.19-3.11-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.17 1.18a11.03 11.03 0 0 1 5.78 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.77.11 3.06.74.81 1.19 1.84 1.19 3.11 0 4.44-2.7 5.41-5.27 5.7.42.36.78 1.06.78 2.14v3.14c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .75Z"/>',
  quote:'<path fill="currentColor" stroke="none" d="M3 5h7.6v7c0 4.8-2.7 7.3-6.8 8v-3.2a4.1 4.1 0 0 0 3.3-4H3Zm10.6 0h7.6v7c0 4.8-2.7 7.3-6.8 8v-3.2a4.1 4.1 0 0 0 3.3-4h-4.1Z"/>',
  left:'<path d="m15 5-7 7 7 7"/>', right:'<path d="m9 5 7 7-7 7"/>', down:'<path d="m5 9 7 7 7-7"/>',
  up:'<path d="m5 15 7-7 7 7"/>',sort:'<path d="m6 9 6-6 6 6M6 15l6 6 6-6"/>',
  scan:'<path d="M3 8V4a1 1 0 0 1 1-1h4m8 0h4a1 1 0 0 1 1 1v4m0 8v4a1 1 0 0 1-1 1h-4m-8 0H4a1 1 0 0 1-1-1v-4"/><rect x="7" y="8" width="10" height="8" rx=".8"/>',
  box:'<path d="M6 4h12m0 16H6M3 7v10m18 0V7"/><path d="M2 2h4v4H2zm16 0h4v4h-4zM2 18h4v4H2zm16 0h4v4h-4z"/>',
  mask:'<path d="M3 11c-2-3 1-8 4-8s6 2 9 1c4-1 7 3 5 7s1 7-4 9-8-2-12-2c-4 0-3-4-2-7Z" fill="currentColor" fill-opacity=".24"/><path d="m7 13 5-5m-1 8 6-6"/>',
  layers:'<path d="M2 7 12 2l10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  expand:'<path d="M8 4H4v4M16 4h4v4M4 16v4h4M16 20h4v-4"/>',
  filter:'<path d="M3 4h18l-7 9v6l-4 2v-8z"/>',
  search:'<circle cx="10.7" cy="10.7" r="7.2"/><path d="m16 16 5 5"/>',
  file:'<path d="M5 3h10l5 5v13H5zM14 3v6h6M8 12h9M8 16h9M12 12v4"/>',
  copy:'<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5V3H3v12h2"/>',
  check:'<path d="m4 12 5 5L20 6"/>',
  bubble:'<path d="M6 3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3h-8l-6 4v-4a2.8 2.8 0 0 1-1-3V6a3 3 0 0 1 3-3Z"/><path d="M7 8h10M7 12h6"/>'
};
const icon = name => `<svg viewBox="0 0 24 24" class="icon" aria-hidden="true">${icons[name]}</svg>`;
$$('[data-icon]').forEach(n=>n.outerHTML=icon(n.dataset.icon));
const esc = value=>String(value).replace(/[&<>"']/g, a=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[a]));
const num = n=>n.toLocaleString('en-US');
const taskName = key=>key==='t1'?'Box grounding':'Mask grounding';
const regimes = {single:'Single target',multi:'Multiple targets',empty:'Target absent'};
const families = ['Crop & weed','Fruit','Wheat head','Pest','Plant disease','Tree canopy'];
const taskSwitch = (target,active)=>{
  $(target).innerHTML=['t1','t2'].map(task=>`<button type="button" data-task="${task}" aria-pressed="${task===active}">${icon(task==='t1'?'box':'mask')}${task.toUpperCase()} · ${task==='t1'?'Boxes':'Masks'}</button>`).join('');
};
const options=(id,values,active)=>{
  const box=$(id);
  box.innerHTML=values.map(([key,label])=>`<option value="${esc(key)}">${esc(label)}</option>`).join('');
  box.value=active;
};
const jump=id=>{
  if(location.hash!==id) history.pushState(null,'',id);
  $(id).scrollIntoView({block:'start'});
};
const sections=$$('main>section');
function scrollSpy(){
  const threshold=Math.min(180,innerHeight*.26);
  let active=sections.filter(s=>s.getBoundingClientRect().top<=threshold).pop()||sections[0];
  if(innerHeight+scrollY>=document.documentElement.scrollHeight-3)active=sections.at(-1);
  for(const a of $$('#nav a')){
    if(a.hash==='#'+active.id)a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  }
}
function menu(open){
  $('#nav').classList.toggle('open',open);
  $('#menu').setAttribute('aria-expanded',open);
  $('#menu').innerHTML=icon(open?'close':'menu');
}
$('#menu').onclick=()=>menu(!$('#nav').classList.contains('open'));
document.addEventListener('click',e=>{
  if(!e.composedPath().includes($('#menu'))&&$('#nav').classList.contains('open'))menu(false);
});
addEventListener('scroll',scrollSpy,{passive:true});
addEventListener('resize',scrollSpy);
function sourceTable(){
  const header=['Dataset','Scene family','T1 dev','T1 test','T2 dev','T2 test','Total'];
  const cols=s=>[s.t1.dev,s.t1.test,s.t2.dev,s.t2.test];
  const cells=values=>[...values,values.reduce((a,b)=>a+b,0)].map(n=>'<td>'+(n?num(n):'–')+'</td>').join('');
  const entries=Object.entries(sources);
  $('#sources').innerHTML='<thead><tr>'+header.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+
    entries.map(([label,s])=>'<tr><th scope="row"><a target="_blank" rel="noopener noreferrer" href="'+esc(s.url)+'">'+esc(label)+'</a></th><td>'+esc(s.family)+'</td>'+cells(cols(s))+'</tr>').join('')+
    '</tbody><tfoot><tr><th scope="row">'+'Total'+'</th><td></td>'+cells([0,1,2,3].map(i=>entries.reduce((n,[,s])=>n+cols(s)[i],0)))+'</tr></tfoot>';
}
function drawBars(){
  $('#bars').innerHTML=['t1','t2'].map(task=>{
    const st=stats[task];
    const colorBars=Object.entries(st.regimes).map(([key,n])=>{
      const desc=`${regimes[key]} · ${num(n)} (${(100*n/st.n).toFixed(1)}%)`;
      return `<button type="button" data-task="${task}" data-type="${key}" style="flex:${n}" title="${desc}" aria-label="${task.toUpperCase()} · ${desc}">${num(n)}</button>`;
    }).join('');
    return `<div class="bar-label"><b>${task.toUpperCase()} · ${taskName(task)}</b><span>${num(st.n)}</span></div><div class="bar">${colorBars}</div>`;
  }).join('');
}
$('#bars').onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  openCase({task:b.dataset.task,type:b.dataset.type});
};
function swipe(el,fn) {
  let start;
  el.addEventListener('touchstart',e=>{start=e.touches.length===1?e.touches[0]:null},{passive:true});
  el.addEventListener('touchend',e=>{
    if(!start)return;
    const dx=e.changedTouches[0].clientX-start.clientX,dy=e.changedTouches[0].clientY-start.clientY;
    if(Math.abs(dx)>45&&Math.abs(dx)>Math.abs(dy)*1.45)fn(dx>0?-1:1);
    start=null;
  },{passive:true});
}
// Coordinates always reference the original full-resolution image.
// Only teaser thumbnails use a custom viewport. The explorer shows every pixel.
function photoURL(c,small=false){
  return 'assets/examples/'+(c.photo||c.tag+(small?'-small.webp':'.webp'));
}
function visual(c,mode='gt',view=null){
  const base=`assets/examples/${c.tag}`;
  const xywh=view||[0,0,c.w,c.h];
  const props=`x="0" y="0" width="${c.w}" height="${c.h}" preserveAspectRatio="none"`;
  const alt=`${c.source} · ${c.query} · ${mode==='raw'?'Original':'Ground truth'}`;
  let objects='';
  if(mode!=='raw'&&c.task==='t1'){
    const color='var(--box)';
    const rects=c.boxes.map(([x,y,r,b])=>`<rect vector-effect="non-scaling-stroke" x="${x}" y="${y}" width="${r-x}" height="${b-y}" />`).join('');
    objects=`<g fill="none" stroke="#0a1e17" stroke-opacity=".42" stroke-width="${view?4.1:3.9}">${rects}</g><g fill="${color}" fill-opacity=".055" stroke="${color}" stroke-width="${view?2.6:2.3}">${rects}</g>`;
  }else if(mode!=='raw'&&c.task==='t2'&&c.count){
    objects=`<image href="${base}.png" ${props}/>`;
  }
  return `<svg class="visual" role="img" aria-label="${esc(alt)}" viewBox="${xywh.join(' ')}" preserveAspectRatio="xMidYMid ${view?'slice':'meet'}" xmlns="http://www.w3.org/2000/svg"><image ${props} href="${photoURL(c)}"/>${objects}</svg>`;
}
const featured=[
  ['t1-0960',[0,376,595,416]],['t1-0603',[61,128,712,490]],['t2-0153',[34,1510,2900,2020]],
  ['t1-0742',[0,0,500,333]],['t2-0559',[0,0,1024,692]],['t2-0127',[0,0,3072,2048]],
  ['t1-0134',[0,70,640,441]],['t2-0600',[0,0,650,433]],['t1-0434',[0,0,3648,2540]]
];
const narrow=matchMedia('(max-width:740px)');
function initShowcase(){
  const viewport=$('#slides'),track=$('#slideTrack'),toggle=$('#slideMotion');
  const reduced=matchMedia('(prefers-reduced-motion:reduce)');
  const count=featured.length;
  track.innerHTML=featured.map(([tag,view])=>{
    const c=cases.find(r=>r.tag===tag);
    const mask=c.task==='t2';
    return `<button type="button" class="slide ${mask?'mask':''}" data-id="${tag}" aria-label="Explore · ${esc(c.query)}">${visual(c,'gt',view)}
      <span class="task-label">${icon(mask?'mask':'box')}${c.task.toUpperCase()} · ${taskName(c.task)}</span>
      <span lang="en" class="slide-query">${icon('bubble')}“${esc(c.query)}”</span></button>`;
  }).join('');
  $('#dots').innerHTML=featured.map((_,i)=>
    `<button class="dot" type="button" aria-label="Show example ${i+1} of ${count}" data-index="${i}"></button>`
  ).join('');
  const dots=$$('#dots button');
  const wrap=n=>(n%count+count)%count;
  let index=0,offset=0,active=-1;
  let paused=reduced.matches,hover=false,touch=false,visible=false;
  let frame=0,last=0,move=null,delay=narrow.matches?6000:1400;
  function showToggle(){
    toggle.innerHTML=icon(paused?'play':'pause');
    toggle.title=paused?'Play slideshow':'Pause slideshow';
    toggle.setAttribute('aria-label',toggle.title);
  }
  // Use the same nine linked examples throughout the loop. Only rotate
  // nodes that are outside the viewport, keeping the offset in card units.
  function draw(){
    while(offset>=1){
      track.append(track.firstElementChild);
      index=wrap(index+1);offset--;
    }
    while(offset<0){
      track.prepend(track.lastElementChild);
      index=wrap(index-1);offset++;
    }
    track.style.transform=`translate3d(calc(var(--step) * ${-offset}),0,0)`;
    if(!narrow.matches){
      // Fade the captions of clipped cards before their words get cut off.
      const fade=Math.min(1,offset*6,(1-offset)*6);
      viewport.style.setProperty('--fade',`${fade*5}%`);
      track.style.setProperty('--first-caption',Math.max(0,1-offset*12));
      track.style.setProperty('--last-caption',Math.max(0,1-(1-offset)*6));
    }
    const first=Math.round(offset),current=wrap(index+first);
    if(active===current)return;
    active=current;
    dots.forEach((el,i)=>{
      if(i===current)el.setAttribute('aria-current','true');
      else el.removeAttribute('aria-current');
    });
    [...track.children].forEach((el,i)=>{
      const exposed=i>=first&&i<first+(narrow.matches?1:3);
      el.tabIndex=exposed?0:-1;
      if(exposed)el.removeAttribute('aria-hidden');
      else el.setAttribute('aria-hidden','true');
    });
  }
  function schedule(){
    if(frame)cancelAnimationFrame(frame);
    frame=0;
    if(document.hidden||!visible||(!move&&(paused||hover||touch||viewport.contains(document.activeElement)))){
      last=0;return;
    }
    frame=requestAnimationFrame(tick);
  }
  function tick(now){
    frame=0;
    const dt=last?Math.min(now-last,64):0;
    last=now;
    if(move){
      move.time=Math.min(move.time+dt,move.duration);
      const progress=(1-Math.cos(Math.PI*move.time/move.duration))/2;
      offset+=move.delta*(progress-move.done);
      move.done=progress;
      if(move.time===move.duration){
        offset=Math.round(offset);
        move=null;
      }
      draw();
    }else if(delay>0){
      delay-=dt;
    }else if(narrow.matches){
      // Hold each phone-sized example still so the full query is readable.
      move={time:0,duration:980,delta:1,done:0};
      delay=6000;
    }else{
      offset+=dt/15000;
      draw();
    }
    schedule();
  }
  function goTo(i){
    const dest=wrap(i);
    let delta=dest-index-offset;
    if(delta>count/2)delta-=count;
    if(delta< -count/2)delta+=count;
    if(viewport.contains(document.activeElement))dots[dest].focus({preventScroll:true});
    if(reduced.matches||Math.abs(delta)<.015){
      offset=Math.round(offset+delta);move=null;draw();
    }else{
      move={time:0,duration:420+Math.abs(delta)*85,delta,done:0,dest};
    }
    delay=narrow.matches?6000:3000;
    schedule();
  }
  const advance=d=>goTo((move?.dest??active)+d);
  $('#slidePrev').onclick=()=>advance(-1);
  $('#slideNext').onclick=()=>advance(1);
  $('#dots').onclick=e=>{
    const b=e.target.closest('button');
    if(b)goTo(Number(b.dataset.index));
  };
  viewport.onclick=e=>{
    const b=e.target.closest('button');
    if(b)openCase({tag:b.dataset.id});
  };
  swipe(viewport,advance);
  $('.showcase').addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();
    const dir=e.key==='ArrowRight'?1:-1;
    if(e.target.closest('#dots'))dots[wrap((move?.dest??active)+dir)].focus({preventScroll:true});
    advance(dir);
  });
  toggle.onclick=()=>{
    paused=!paused;delay=paused?0:(narrow.matches?6000:0);
    showToggle();schedule();
  };
  viewport.addEventListener('pointerenter',e=>{if(e.pointerType!=='touch'){hover=true;schedule()}});
  viewport.addEventListener('pointerleave',()=>{hover=false;schedule()});
  viewport.addEventListener('focusin',schedule);
  viewport.addEventListener('focusout',()=>queueMicrotask(schedule));
  viewport.addEventListener('touchstart',()=>{touch=true;schedule()},{passive:true});
  for(const event of ['touchend','touchcancel']){
    viewport.addEventListener(event,()=>{touch=false;schedule()},{passive:true});
  }
  document.addEventListener('visibilitychange',schedule);
  new IntersectionObserver(entries=>{
    visible=entries.at(-1).isIntersecting;
    schedule();
  }).observe(viewport);
  function resetLayout(){
    move=null;offset=Math.round(offset);active=-1;
    delay=narrow.matches?6000:1400;
    draw();showToggle();schedule();
  }
  reduced.addEventListener('change',()=>{paused=reduced.matches;resetLayout()});
  narrow.addEventListener('change',()=>{
    resetLayout();menu(false);$('#findModel').placeholder=narrow.matches?'Search':'Search models';
  });
  resetLayout();
}

// Interactive examples
const examples={task:'t1',family:'all',type:'all',index:0,mode:'gt'};
const filtered=()=>cases.filter(c=>c.task===examples.task&&(examples.family==='all'||c.family===examples.family)&&(examples.type==='all'||c.type===examples.type));
const current=()=>filtered()[examples.index];
function openCase({task,tag,type='all'}){
  const entry=tag&&cases.find(c=>c.tag===tag);
  Object.assign(examples,{task:entry?entry.task:task,family:'all',type,index:0,mode:'gt'});
  if(entry)examples.index=filtered().findIndex(c=>c.tag===tag);
  renderExamples();
  jump('#examples');
}
function renderExamples(){
  const {task,family}=examples;
  const subset=cases.filter(c=>c.task===task);
  const available=family==='all'?subset:subset.filter(c=>c.family===family);
  const types=Object.entries(regimes).filter(([key])=>available.some(c=>c.type===key));
  if(!types.some(([key])=>key===examples.type))examples.type='all';
  taskSwitch('#galleryTask',task);
  options('#family',[['all','All scenes'],...families.filter(f=>subset.some(c=>c.family===f)).map(f=>[f,f])],family);
  options('#regime',[['all','All query types'],...types],examples.type);
  $('#filmstrip').innerHTML=filtered().map((c,i)=>`<button type="button" class="thumb" data-index="${i}" title="${esc(c.query)}" aria-label="${esc(c.query)} · ${esc(c.source)} · ${i+1}"><img alt="" loading="lazy" width="76" height="55" src="${photoURL(c,true)}"></button>`).join('');
  $('#filmstrip').scrollLeft=0;
  updateExample();
}
function updateExample(){
  const c=current(),total=filtered().length;
  $('#casePrev').disabled=$('#caseNext').disabled=total<2;
  $('#caseMeta').innerHTML=`<span>${esc(c.family)}</span><span>${regimes[c.type]}</span>`;
  $('#caseQuery').textContent='“'+c.query+'”';
  $('#caseNumber').textContent=`${examples.index+1} / ${total}`;
  const source=sources[c.srcKey.startsWith('magefruits_')?'MegaFruits':c.source];
  $('#caseSource').innerHTML=`<a target="_blank" rel="noopener noreferrer" href="${esc(source.url)}">${esc(c.source)}</a> <code>${esc(c.id)}</code>`;
  let gt='No matching target is annotated. The expected output is empty.';
  if(c.count&&c.task==='t1')gt=c.count===1?'One bounding box marks the target.':`${c.count} bounding boxes mark the selected targets.`;
  if(c.count&&c.task==='t2')gt=c.count===1?'The mask covers one target.':`One foreground mask covers all ${c.count} selected targets.`;
  $('#gtText').textContent=gt;
  $('#lightTitle').textContent=`${c.task.toUpperCase()} · “${c.query}”`;
  $$('.thumb').forEach((b,k)=>{
    if(k===examples.index)b.setAttribute('aria-current','true');
    else b.removeAttribute('aria-current');
  });
  const strip=$('#filmstrip'),thumb=$('.thumb[aria-current]');
  const clip=strip.getBoundingClientRect(),bounds=thumb.getBoundingClientRect();
  if(bounds.right>clip.right || bounds.left<clip.left){
    strip.scrollLeft+=bounds.left-clip.left-(clip.width-bounds.width)/2;
  }
  renderLayers();
}
function renderLayers(){
  const c=current(),mode=examples.mode;
  const layers=[['raw','Original'],['gt','Ground truth']];
  const controls=`<div class="overlay-group" role="group" aria-label="Image layer">${layers.map(([key,label])=>`<button type="button" data-mode="${key}" data-layer="${key==='gt'&&c.task==='t2'?'mask':key}" aria-pressed="${key===mode}">${label}</button>`).join('')}</div>`;
  const note=mode==='gt'&&!c.count?'<div class="empty-hint">Empty ground truth</div>':'';
  const frame=visual(c,mode)+note;
  $('#stage').innerHTML=frame;
  $('#overlayControls').innerHTML=controls;
  if($('#lightbox').open){
    $('#large').innerHTML=frame;
    $('#lightControls').innerHTML=controls;
  }
}
function nextCase(delta){
  const count=filtered().length;
  examples.index=(examples.index+delta+count)%count;
  updateExample();
}
$('#galleryTask').onclick=e=>{
  const b=e.target.closest('button');
  if(!b||examples.task===b.dataset.task)return;
  Object.assign(examples,{task:b.dataset.task,family:'all',type:'all',index:0,mode:'gt'});
  renderExamples();
};
for(const [sel,key] of [['#family','family'],['#regime','type']]){
  $(sel).onchange=e=>{
    examples[key]=e.target.value;
    examples.index=0;
    renderExamples();
  };
}
$('#casePrev').onclick=()=>nextCase(-1);
$('#caseNext').onclick=()=>nextCase(1);
$('#filmstrip').onclick=e=>{
  const b=e.target.closest('.thumb');
  if(b){examples.index=+b.dataset.index;updateExample()}
};
$('#enlarge').onclick=()=>{
  $('#lightbox').showModal();
  renderLayers();
};
function clearDialog(){
  $('#large').replaceChildren();
  $('#lightControls').replaceChildren();
}
$('#close').onclick=()=>{clearDialog();$('#lightbox').close()};
$('#lightbox').onclick=e=>{if(e.target===$('#lightbox'))$('#lightbox').close()};
$('#lightbox').onclose=()=>{if(!$('#lightbox').open)clearDialog()};
for(const el of [$('#overlayControls'),$('#lightControls')]){
  el.onclick=e=>{
    const b=e.target.closest('button');
    if(!b)return;
    examples.mode=b.dataset.mode;
    renderLayers();
    el.querySelector('[aria-pressed=true]').focus({preventScroll:true});
  };
}
swipe($('#stage'),nextCase);
swipe($('#large'),nextCase);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&$('#nav').classList.contains('open'))menu(false);
  if(e.target.matches('input,select,textarea')||e.altKey||e.ctrlKey||e.metaKey)return;
  if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
  const dir=e.key==='ArrowRight'?1:-1;
  if($('#lightbox').open||e.target.closest('#examples')){
    e.preventDefault();nextCase(dir);
    if(e.target.closest('.filmstrip'))$('.thumb[aria-current]').focus({preventScroll:true});
  }
});

// Results reflect the main zero-shot protocol. Rankings use the displayed precision.
const metrics={
  t1:[
    ['All@.5','Mean Set-F1 over all 1,288 queries with a box IoU threshold of 0.50. Correct empty outputs receive full credit.'],
    ['Fam@.5','Mean of the six scene-family Set-F1 scores at IoU 0.50, including target-absent queries.'],
    ['All@.75','Mean Set-F1 over all queries with a stricter box IoU threshold of 0.75.'],
    ['S-Acc','Fraction of 621 single-target queries with exactly one prediction matching the target at IoU ≥ 0.50.'],
    ['M-F1','Mean Set-F1 on 468 multi-target queries after one-to-one box matching at IoU ≥ 0.50.'],
    ['E-Acc','Fraction of 199 target-absent queries with empty output after normalization. This can include failed responses normalized to empty.']
  ],
  t2:[
    ['All-mIoU','Mean IoU over 603 positive queries. Each query compares one predicted mask with the union of all selected target masks.'],
    ['Fam-mIoU','Mean of the positive-query mIoU scores for crop, weed, fruit and disease. The evaluator scores crops and weeds separately.'],
    ['cIoU','Total intersection divided by total union across positive queries. Large regions contribute more pixels.'],
    ['IoU@.50','Fraction of positive queries reaching mask IoU ≥ 0.50.'],
    ['IoU@.75','Fraction of positive queries reaching mask IoU ≥ 0.75.'],
    ['E-Acc','Fraction of 106 target-absent queries with an empty foreground mask under the evaluation pipeline.']
  ]
};
const lb={task:'t1',view:'main',group:'all',search:'',col:0,dir:-1};
const familyKeys=()=>families.filter(key=>board[lb.task][0].families[key]);
function displayMetrics(){
  if(lb.view==='main')return metrics[lb.task];
  return familyKeys().map(key=>{
    const n=board[lb.task][0].families[key].n;
    const unit=lb.task==='t1'?'Set-F1@0.5':'mIoU';
    return [key,unit+' · '+n+' positive queries'];
  });
}
const values=m=>lb.view==='main'?m.scores:familyKeys().map(k=>m.families[k].score);
function ranked(){
  const {task,col,dir}=lb;
  const list=board[task].map((m,i)=>({...m,i,scores:values(m)})).sort((a,b)=>b.scores[col]-a.scores[col]||b.scores[0]-a.scores[0]||a.i-b.i);
  list.forEach((m,k)=>{m.rank=k>0&&m.scores[col]===list[k-1].scores[col]?list[k-1].rank:k+1});
  if(dir===1)list.reverse();
  return list.filter(m=>(lb.group==='all'||m.group===lb.group)&&m.name.toLowerCase().includes(lb.search.toLowerCase().trim()));
}
function boardRows(){
  const {task,col,dir}=lb, rows=ranked();
  const columns=displayMetrics();
  const maxima=columns.map((_,j)=>Math.max(...board[task].map(r=>values(r)[j])));
  $('#scores thead').innerHTML='<tr><th scope="col">#</th><th scope="col">'+'Model'+'</th>'+columns.map(([label,en],j)=>{
    const sorting=col===j?(dir<0?'descending':'ascending'):'none';
    return `<th scope="col" aria-sort="${sorting}"><button type="button" title="${esc(en)}" data-col="${j}">${label}${icon(col===j?dir<0?'down':'up':'sort')}</button></th>`;
  }).join('')+'</tr>';
  $('#scores tbody').innerHTML=rows.map(m=>`<tr><td>${m.rank}</td><th scope="row">${esc(m.name)}</th>${m.scores.map((v,j)=>`<td class="${v===maxima[j]?'best':''}${j===col?' active':''}">${v.toFixed(4)}</td>`).join('')}</tr>`).join('');
  $('#noModels').hidden=rows.length>0;
  const label=columns[col][0];
  $('#boardCount').textContent=`${rows.length} of 13 models · Ranked by ${label}`;
}
function renderBoard(){
  const {task}=lb;
  taskSwitch('#boardTask',task);
  const n=num(stats[task].splits.test);
  const isBox=task==='t1';
  $('#boardSummary').textContent=`Zero-shot results on ${n} test queries. ${isBox?'Set-F1 measures box matching.':'Mask IoU uses the 603 positive queries.'}`;
  options('#boardView',[['main','Main results'],['families','By family']],lb.view);
  $('#familyInfo').hidden=lb.view==='main';
  $('#familyInfo').textContent=isBox?'Set-F1@0.5 for 1,089 positive queries, grouped by target family.':'mIoU for 603 positive queries. This breakdown pools crops and weeds, which the main Fam-mIoU scores separately.';
  const groups=[...new Set(board[task].map(m=>m.group))];
  options('#category',[['all','All model types'],...groups.map(g=>[g,g])],lb.group);
  $('#findModel').placeholder=narrow.matches?'Search':'Search models';
  $('#findModel').value=lb.search;
  boardRows();
}
$('#boardTask').onclick=e=>{
  const b=e.target.closest('button');
  if(!b||b.dataset.task===lb.task)return;
  Object.assign(lb,{task:b.dataset.task,group:'all',search:'',col:0,dir:-1});
  renderBoard();
  $('#leaderboard .scroll-table').scrollLeft=0;
};
$('#scores thead').onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  const col=+b.dataset.col;
  lb.dir=lb.col===col?-lb.dir:-1;
  lb.col=col;
  boardRows();
  $('#scores thead [data-col="'+col+'"]').focus({preventScroll:true});
};
$('#boardView').onchange=e=>{
  Object.assign(lb,{view:e.target.value,col:0,dir:-1});
  renderBoard();$('#leaderboard .scroll-table').scrollLeft=0;
};
$('#category').onchange=e=>{lb.group=e.target.value;boardRows()};
$('#findModel').oninput=e=>{lb.search=e.target.value;boardRows()};
$('#reset').onclick=()=>{lb.group='all';lb.search='';renderBoard();$('#findModel').focus()};
let copyTimer;
$('#copy').onclick=async()=>{
  clearTimeout(copyTimer);
  const source=$('#bib'),value=source.textContent;
  let copied=false;
  try{await navigator.clipboard.writeText(value);copied=true}catch{
    const range=document.createRange(),sel=window.getSelection();
    range.selectNodeContents(source);sel.removeAllRanges();sel.addRange(range);
    try{copied=document.execCommand('copy')}catch{}
    if(copied)sel.removeAllRanges();
  }
  if(copied){
    $('#copy').innerHTML=icon('check')+'Copied';
    $('#copyStatus').textContent='';
  }else $('#copyStatus').textContent='Citation selected. Press Ctrl+C or ⌘C to copy.';
  copyTimer=setTimeout(()=>{$('#copy').innerHTML=icon('copy')+'Copy BibTeX';$('#copyStatus').textContent=''},2200);
};
initShowcase();drawBars();sourceTable();renderExamples();renderBoard();scrollSpy();
addEventListener('load',scrollSpy);
