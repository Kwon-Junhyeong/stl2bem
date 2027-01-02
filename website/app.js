'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const paths={
  github:'M9 22v-3.6c-4 1-4-2-5-2.5M15 22v-3.8c0-1-.2-1.5-.7-2C17.5 16 21 15 21 9.5a5 5 0 0 0-1.5-3.7c.4-1.1.3-2.5-.1-3.6-1.5-.1-3.5.9-4.3 1.5a15 15 0 0 0-6.2 0C8 3.1 6 2.1 4.6 2.2c-.4 1.1-.5 2.5-.1 3.6A5 5 0 0 0 3 9.5C3 15 6.5 16 9.7 16.2c-.5.5-.7 1-.7 2',
  out:'M6 18 18 6M6 6h12v12',right:'m9 6 6 6-6 6',arrow:'M4 12h16m-7-7 7 7-7 7',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  copy:'M9 9h12v12H9zM5 15H3V3h12v2',expand:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  split:'M12 3a9 9 0 0 0 0 18V3a9 9 0 0 1 0 18m0-4 5-5m-5 0 4-4',
  reset:'M3 4v6h6M3 10a9 9 0 1 1 1 7',menu:'M3 7h18M3 17h18',play:'M6 3 21 12 6 21Z',pause:'M5 4h4v16H5zM15 4h4v16h-4z',
  x:'M6 6l12 12M6 18 18 6',minus:'M5 12h14',plus:'M5 12h14M12 5v14',check:'M4 13l5 5L20 6'
};
function icon(k){
  return '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.85" stroke-linejoin="round" stroke-linecap="round" fill="'+(['play','pause'].includes(k)?'currentColor':'none')+'"><path d="'+paths[k]+'"/></svg>'
}
$$('[data-i]').forEach(el=>el.innerHTML=icon(el.dataset.i));
const catalog={
  t1:['Booster T1','2 kHz','How does a head turn change the pressure?','Scattering',9,'Head pose / source','Head and torso adapted from Booster Robotics. Compare three head poses with four incident directions each.'],
  sensor:['Sensor housing','0.8–5 kHz','Follow the field around the cooling fins.','Scattering',3,'Frequency','A plane wave illuminates a finned enclosure. Switch frequency to compare the pressure on the same housing.'],
  knot:['Trefoil knot','4.2 kHz','Compare rigid and absorbing surfaces.','Boundaries',0,'Boundary condition','Keep the geometry and incident wave fixed. Change the normalized admittance of the surface.'],
  wells:['Seven wells','0.66–1.65 kHz','Which cavity responds most strongly?','Resonance',1,'Frequency','Look inside seven cavities of different depths. Change the frequency and compare pressure near their ends.'],
  reflection:['Ring','4 kHz','Vary floor clearance or source distance.','Boundaries',0,'Excitation','The first two cases include a rigid floor. The point source cases have no floor. Only the ring surface is shown.'],
  lattice:['Post array','3.15 kHz','Trace a wave through three rows of posts.','Scattering',0,'Frequency','Fifteen posts share a rigid base. Adjust the phase of the incident wave to explore one cycle.'],
  impeller:['Stationary impeller','3.89 kHz','Move the source around the blades.','Scattering',62,'Source angle','Compare 72 directions in 5° increments. The impeller stays still while the incident plane wave changes direction.'],
  wing:['Swept test wing','0.68–2.75 kHz','See wavelength change over a fixed span.','Scattering',2,'Frequency','This synthetic surface has a span of 280 mm. Compare pressure bands as the wavelength decreases.']
};
function surface(canvas,key,i,small=false){
  const v=new Surface(canvas,models[key],i,small);
  v.reset();
  if(['sensor','wells'].includes(key))v.tones='amber';
  if(['lattice','wing'].includes(key))v.mode='instant';
  return v;
}
function range(el,n){
  el.value=n;
  el.style.setProperty('--at',n/el.max*100+'%');
  $('output[for="'+el.id+'"]').textContent=n+'°';
}
const hero=surface($('#heroModel'),'impeller',62);
hero.hero=true;
hero.mode='split';
let timer=0,detail,processView;
function angle(i){
  hero.pickRun(i);range($('#angle'),i*5);hero.render()
}
function play(on){
  clearInterval(timer);
  timer=on?setInterval(()=>angle((hero.i+1)%72),152):0;
  $('#play').innerHTML=icon(on?'pause':'play');
  $('#play').setAttribute('aria-label',on?'Pause source sweep':'Play source sweep')
}
$('#play').onclick=()=>play(!timer);
$('#angle').oninput=e=>{play(false);angle(e.target.value/5)};
$('#change').onclick=()=>{
  const modes={split:'pressure',pressure:'mesh',mesh:'split'};
  hero.mode=modes[hero.mode];
  $('#cue').textContent={split:'Mesh and pressure magnitude',mesh:'Surface mesh',pressure:'Pressure magnitude'}[hero.mode];
  hero.render()
};
$('#reset').onclick=()=>{play(false);hero.reset();hero.mode='mesh';$('#change').click();angle(62)};
$('#expand').onclick=()=>inspect('impeller',-1,true);
hero.attach(id=>{if(id>=0)inspect('impeller',id,true)},()=>play(false));
new IntersectionObserver(([e])=>{if(!e.isIntersecting)play(false)}).observe(hero.c);
document.onvisibilitychange=()=>{if(document.hidden)play(false)};
angle(62);
const cards=new Map();
const resize=new ResizeObserver(entries=>{
  for(const {target:el} of entries){
    if(!el.clientWidth)continue;
    if(cards.has(el)){
      const key=cards.get(el);
      surface(el,key,catalog[key][4],true).render()
    }else if(el===hero.c)hero.render();
    else if(el===detail?.c)detail.render();
    else if(el===processView?.c)processView.render()
  }
});
resize.observe(hero.c);
resize.observe($('#model'));
const toggle=(sel,active)=>$$(sel).forEach(b=>b.setAttribute('aria-pressed',String(b===active)));
$$('[data-filter]').forEach(btn=>btn.onclick=()=>{
  toggle('[data-filter]',btn);
  $$('.card').forEach(c=>c.hidden=btn.dataset.filter!=='All'&&btn.dataset.filter!==c.dataset.group)
});
function workflow(){
  processView=surface($('#processModel'),'sensor',1);
  resize.observe(processView.c);
  $$('[data-step]').forEach((btn,i)=>btn.onclick=()=>{
    toggle('[data-step]',btn);
    processView.mode=['mesh','split','pressure'][i];
    $('#stepText').textContent=['Sensor housing, surface mesh','Surface elements and pressure at 2 kHz','Surface pressure magnitude at 2 kHz'][i];
    processView.render()
  });
  $('[data-step]').click();
}
for(const [key,[name,freq,desc,group]] of Object.entries(catalog)){
  const card=document.createElement('button');
  card.className='card';card.dataset.group=group;card.dataset.key=key;
  card.innerHTML='<div class="thumb"><canvas aria-hidden="true"></canvas><i>'+icon('expand')+'</i></div><div class="cardTitle">'+name+'<small>'+freq+'</small></div><p>'+desc+'</p>';
  $('#studies').append(card);
  card.disabled=true;
  function ready(){
    const canvas=card.querySelector('canvas');
    cards.set(canvas,key);resize.observe(canvas);
    card.disabled=false;card.onclick=()=>inspect(key);
    if(key==='sensor')workflow()
  }
  if(models[key])ready();
  else{
    const s=document.createElement('script');s.src='assets/'+key+'.js';s.onload=ready;
    s.onerror=()=>card.querySelector('p').textContent='Missing data. Keep the assets folder next to index.html.';
    document.head.append(s)
  }
}
const gradients={
  heat:'#180b41,#321785,#551eb6,#9819a0,#d31b69,#f73631,#ff6d13,#ffb027,#ffed81',
  amber:'#242d3b,#5c6876,#a1adb8,#d8dce0,#fadbb0,#ff9b34,#fb5808,#b82e04',
  instant:'#2a1571,#5c4aad,#999fd0,#f5f4f7,#ffb86e,#f86517,#b4250e'
};
function probe(id){
  const v=detail;
  v.focus=Number.isInteger(id)&&id>=0&&id<v.p.length/2?id:-1;
  const a=v.p[2*id],b=v.p[2*id+1];
  $('#values').textContent=v.focus<0?'Drag to rotate. Select a triangle.':
    '#'+id+'  |p| = '+Math.hypot(a,b).toPrecision(5)+'   ∠ '+(Math.atan2(b,a)*180/Math.PI).toFixed(2)+'°';
  v.render()
}
function display(){
  const v=detail;
  v.pickRun(Number($('#cases').value));
  v.mode=$('#mode').value;
  v.lit=!$('#flat').checked;v.flat=!v.lit;
  const inst=v.mode==='instant',mesh=v.mode==='mesh',limit=v.limit();
  $('#phaseBox').hidden=!inst;
  $('#flat').disabled=mesh;
  $('.key').hidden=mesh;
  $('#colors').style.background='linear-gradient(to right,'+gradients[inst?'instant':v.tones]+')';
  $('#limits').innerHTML='<span>'+(inst?'−'+limit:'0')+'</span>'+(inst?'<span>0</span>':'')+'<span>'+limit+'</span>';
  $('#valueName').textContent=inst?'Instantaneous pressure ratio':'Pressure magnitude ratio';
  $('#scaleNote').textContent='Pressure is relative to the direct incident wave at the model origin. '+(mesh?'Showing surface triangles.':(['reflection','wells'].includes(v.m.model)?'Asinh':'Linear')+' scale, clipped at the endpoints. '+(v.lit?'Colors are smoothed and shaded.':'Each face shows its own value.'))+' The probe reads the saved complex sample.';
  const input=$('#element');
  input.max=v.p.length/2-1;
  $('#maximum').textContent='(0–'+input.max+')';
  input.value=v.focus>=0?v.focus:'';
  probe(v.focus)
}
function inspect(key,id=-1,fromHero=false){
  play(false);
  const [name,freq,,,i,label,desc]=catalog[key],d=$('#inspect');
  $('#title').textContent=name+'  /  '+freq;
  $('#about').textContent=desc;
  $('#caseLabel').textContent=label;
  $('#cases').replaceChildren(...models[key].runs.map((r,j)=>new Option(r.label,j)));
  $('#details').href='https://github.com/Kwon-Junhyeong/stl2bem/blob/v0.14.0/docs/'+key+'.md';
  detail=surface($('#model'),key,fromHero?hero.i:i);
  if(fromHero){detail.az=hero.az;detail.el=hero.el}
  $('#cases').value=detail.i;
  $('#mode').value=detail.mode;
  $('#flat').checked=false;
  range($('#phase'),0);
  detail.focus=id;
  detail.attach(n=>{$('#element').value=n<0?'':n;probe(n)},()=>{});
  d.showModal();display();d.scrollTop=0;
}
$('#cases').onchange=$('#mode').onchange=$('#flat').onchange=display;
$('#phase').oninput=e=>{detail.phase=+e.target.value;range(e.target,detail.phase);detail.render()};
$('#element').oninput=e=>probe(e.target.valueAsNumber);
$('#homeView').onclick=()=>{detail.reset();detail.render()};
for(const s of ['plus','minus'])$('#'+s).onclick=()=>{
  detail.zoom=Math.min(4,Math.max(.65,detail.zoom*(s==='plus'?1.25:.8)));
  detail.dirty=true;detail.render()
};
$('#inspect').onclose=()=>{if(detail){cancelAnimationFrame(detail.frame);detail.buffers=null;detail=null}};
$$('dialog').forEach(d=>{
  d.querySelector('.close').onclick=()=>d.close();
  d.onclick=e=>{
    const {top,bottom,left,right}=d.getBoundingClientRect();
    if(e.target===d&&(e.clientX<left||e.clientX>right||e.clientY<top||e.clientY>bottom))d.close()
  };
});
$('#example').textContent=exampleCode;
$$('[data-start]').forEach(btn=>btn.onclick=()=>{play(false);$('#start').showModal();$('#start').scrollTop=0});
let tid;
$$('[data-copy],[data-example]').forEach(btn=>btn.onclick=async()=>{
  const content=btn.dataset.copy||exampleCode;
  let ok=false;
  try{await navigator.clipboard.writeText(content);ok=true}catch{
    const el=document.createElement('textarea');
    el.value=content;el.style.position='fixed';el.style.opacity=0;
    (btn.closest('dialog')||document.body).append(el);el.select();
    try{ok=document.execCommand('copy')}finally{el.remove();btn.focus()}
  }
  const toast=$('#toast');
  (btn.closest('dialog')||document.body).append(toast);
  toast.textContent=ok?'Copied':'Select the text to copy manually';
  toast.classList.add('on');clearTimeout(tid);
  tid=setTimeout(()=>toast.classList.remove('on'),1600);
  if(ok){
    btn.querySelector('i').innerHTML=icon('check');
    setTimeout(()=>btn.querySelector('i').innerHTML=icon('copy'),1600)
  }
});
function menu(open){
  $('#nav').classList.toggle('open',open);
  $('.menu').setAttribute('aria-expanded',String(open));
  $('.menu').innerHTML=icon(open?'x':'menu')
}
$('.menu').onclick=()=>menu(!$('#nav').classList.contains('open'));
document.addEventListener('click',e=>{
  if($('#nav').classList.contains('open')&&!e.composedPath().includes($('.menu')))menu(false)
});
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
const number=n=>Number(n).toLocaleString('en-US');
for(const f in plate)$('#hz').add(new Option(+f?number(f)+' Hz':'All frequencies',f));
$('#hz').onchange=()=>{
  const f=$('#hz').value,counts=plate[f],rows=['Increase','Decrease','Within ±0.5 dB','Recheck','Weak signal'];
  $('#studyRows').innerHTML=rows.map((name,i)=>'<div>'+name+'<b>'+number(counts[i])+'</b></div>').join('');
  $('#studyNote').textContent=number(counts.reduce((x,y)=>x+y))+' samples across 216 directions. '+(+f?([2750,6875,8000].includes(+f)?'Three':'Two')+' mesh pairs.':'The third mesh pair covers 2,750, 6,875 and 8,000 Hz.')+' A recheck means the sampled range crosses a decision boundary.'
};
$('#hz').onchange();
$$('a[href^="https://"]').forEach(a=>{a.target='_blank';a.rel='noopener noreferrer'});
