// Draw the solved surface on its original triangular mesh. The depth and face
// buffers let a pointer pick an actual BEM element, including inside a recess.
(() => {
  const root = document.querySelector('#inspector');
  const s = JSON.parse(document.getElementById('surface').textContent);
  const get = query => root.querySelector(query);
  const canvas = get('canvas'), ctx = canvas.getContext('2d', {alpha:false});
  const mode = get('[name=display]'), select = get('[name=case]'), phase = get('[name=phase]');
  const info = get('output'), lighting=get('[name=shade]'), indexBox=get('[name=index]');
  function unpack(b64, type) {
    const binary=atob(b64), bytes=new Uint8Array(binary.length);
    for(let j=0;j<bytes.length;j++)bytes[j]=binary.charCodeAt(j);
    return new type(bytes.buffer);
  }
  let vertices=unpack(s.v,Float32Array), faces=unpack(s.f,Uint16Array);
  const samples=s.runs.map(r=>unpack(r.pressure,Float32Array));
  const ramp=unpack(s.palette,Uint8Array);
  for(const [i,study] of s.runs.entries())select.add(new Option(study.label,i));
  if(samples.length===1){
    select.disabled=true;
    select.classList.add('fixed');
  }
  indexBox.max=faces.length/3-1;
  function defaults(){
    select.selectedIndex=s.model==='wing'?2:s.model==='sensor'?3:s.model==='impeller'?1:s.model==='t1'?4:0;
    mode.selectedIndex=s.model==='wing'?1:0;
    phase.step='any';
    phase.value=s.model==='wing'?0.55*180/Math.PI:0;
    lighting.checked=false;
  }
  defaults();
  let points=new Float32Array(vertices.length);
  const w=canvas.width,h=canvas.height, buf=ctx.createImageData(w,h);
  const zbuf=new Float32Array(w*h), faceIndex=new Int32Array(w*h);
  let az=0,el=s.model==='wells'? .59 : 0,start=null,focused=-1,topView=false;
  let base = new Float32Array(vertices.length);
  let size=0, shape='zero';
  const initial={vertices,faces};
  function geometry(name){
    if(!s.poses || !name || shape===name || s.model!=='t1')return;
    shape=name;
    const m=s.poses[name];
    vertices=m?unpack(m.v,Float32Array):initial.vertices;
    faces=m?unpack(m.f,Uint16Array):initial.faces;
    indexBox.max=faces.length/3-1;
    points=new Float32Array(vertices.length);
    base=new Float32Array(vertices.length);
    indexBox.value='';
    focused=-1;
    project();
  }
  function project(){
  size=0;
  for(let i=0;i<vertices.length;i+=3) {
    for(let k=0;k<3;k++){
      let val=0;
      for(let j=0;j<3;j++)val+=s.r[k][j]*(vertices[i+j]-s.o[j]);
      base[i+k]=val;
    }
    size=Math.max(size, Math.hypot(...base.subarray(i,i+3)));
  }
  }
  project();
  function describe(id){
    if(id<0)return;
    const p=samples[+select.value], re=p[id*2], im=p[id*2+1];
    info.textContent='Triangle '+id+'    |p| = '+Math.hypot(re,im).toFixed(3)+'    Phase '+(Math.atan2(im,re)*180/Math.PI).toFixed(1)+'°';
    if(mode.value==='Instantaneous'){
      const t=+phase.value*Math.PI/180;
      info.textContent+='    p(t) = '+(Math.cos(t)*re-Math.sin(t)*im).toFixed(3);
    }
    focused=id;indexBox.value=id;
  }
const levelKey = get('.scale');
  const strip = get('.colourbar');
  const ticks = get('.ticks');
  let previousKey='';
  function showScale(abs,mesh,limit,compress,scale) {
    const key=[abs,mesh,limit,compress,lighting.checked].join('/');
    if (key===previousKey) return;
    previousKey=key;
    strip.hidden=ticks.hidden=mesh;
    if (mesh) {
      levelKey.textContent='Surface mesh. Each outlined triangle is one boundary element.';
      return;
    }
    const count=abs?256:257, start=abs?0:256;
    const colors=Array.from({length:count},(_,n)=>{
      const j=3*(start+n);
      return 'rgb('+ramp[j]+','+ramp[j+1]+','+ramp[j+2]+')';
    });
    strip.style.backgroundImage='linear-gradient(to right,'+colors.join(',')+')';
    ticks.replaceChildren();
    const values=abs?(compress?[0,1,limit===48?8:2,limit]:[0,s.model==='sensor'?1:limit/2,limit]):
      (compress?[-limit,-1,0,1,limit]:[-limit,0,limit]);
    for (const v of values){
      const u=abs?scale(v):.5+.5*Math.sign(v)*scale(Math.abs(v));
      const t=document.createElement('span');
      t.textContent=String(+v.toFixed(3)).replace('-','−');
      t.style.left=(u*100)+'%';
      t.style.transform='translateX('+(u===0?0:u===1?-100:-50)+'%)';
      ticks.append(t);
    }
    const name=abs?'Pressure magnitude |p|':'Instantaneous pressure p(t)';
    const state=lighting.checked?'Shape lighting changes the displayed colours.':'Lighting off.';
    const transform=compress?'Compressed scale (asinh).':'Linear scale.';
    const sign=abs?(s.model==='sensor'?' Grey is below the incident amplitude. Orange is above it.':' Violet marks low magnitudes and red marks high ones.'+(['impeller','t1'].includes(s.model)?' Values above '+limit+' share the top colour.':'')): ' Blue-grey is negative, light grey is near zero and orange is positive. In the sections, dashed contours are negative and solid contours are positive.';
    const reference = s.model==='t1' ? ' The source direction is relative to the turned head.' :
      s.model==='reflection' ? ' Only the ring surface is shown. The sections show the surrounding air.' :
      s.model==='impeller' ? ' Source azimuth is measured in model coordinates, independent of the camera.' : '';
    levelKey.textContent=name+'. '+transform+' '+state+sign+reference;
  }

  let normalTable=null;
  function buildNormals(){
    const table=new Float32Array(faces.length);
    for(let i=0;i<faces.length;i+=3){
      const a=3*faces[i],b=3*faces[i+1],c=3*faces[i+2];
      const u=vertices[b]-vertices[a],v=vertices[b+1]-vertices[a+1],w=vertices[b+2]-vertices[a+2];
      const x=vertices[c]-vertices[a],y=vertices[c+1]-vertices[a+1],z=vertices[c+2]-vertices[a+2];
      const nx=v*z-w*y,ny=w*x-u*z,nz=u*y-v*x;
      const len=Math.hypot(nx,ny,nz)||1;
      table[i]=nx/len;table[i+1]=ny/len;table[i+2]=nz/len;
    }
    return table;
  }
  function draw(){
    const lastMesh=vertices;
    geometry(s.runs[+select.value].shape);
    if(!normalTable||lastMesh!==vertices)normalTable=buildNormals();
    const modeName=mode.value, data=samples[+select.value];
    const ca=Math.cos(az), sa=Math.sin(az), ce=Math.cos(el), se=Math.sin(el);
    let f=Math.min(.86*w/s.span,.47*h/size);
    const t=+phase.value*Math.PI/180;
    get('[name=phase]').disabled=modeName!=='Instantaneous';
    get('.angle').textContent=Number((+phase.value).toFixed(2))+'°';
    if(focused<0)info.textContent=modeName==='Instantaneous'?'Select a triangle to read its signed pressure, magnitude and phase.':'Select a triangle to read its magnitude and phase.';
    const point=s.model==='reflection' && +select.value>=2;
    const limit=point?s.pointLimit:s.limit;
    const compress=point||['wells','reflection'].includes(s.model);
    const scale=x=>compress?Math.asinh(x)/Math.asinh(limit):x/limit;
    showScale(modeName==='Magnitude',modeName==='Mesh',limit,compress,scale);
    for(let i=0;i<base.length;i+=3) {
      let x=base[i],y=base[i+1],z=base[i+2];
      if(topView){x=vertices[i]-s.o[0];y=vertices[i+1]-s.o[1];z=vertices[i+2]-s.o[2]}
      const r=-sa*x+ca*z;
      points[i]=w*.5+(ca*x+sa*z)*f;
      points[i+1]=h*.5-(ce*y-se*r)*f;
      points[i+2]=(se*y+ce*r)*f;
    }
    zbuf.fill(-1e7);faceIndex.fill(-1);
    const pix=buf.data;
    for(let i=0;i<pix.length;i+=4){
      const y=i/(4*w*h),x=(i/4)%w/w,glow=16*Math.max(0,1-Math.hypot(x-.35,y-.23)*1.18);
      pix[i]=8+glow;pix[i+1]=17+glow*1.3;pix[i+2]=31+glow*1.65;pix[i+3]=255;
    }
    for(let j=0;j<faces.length;j+=3) {
      const i=3*faces[j], k=3*faces[j+1], l=3*faces[j+2], id=j/3;
      const x=points[l],y=points[l+1],z=points[l+2];
      const ax=points[i]-x,ay=points[i+1]-y,az0=points[i+2]-z;
      const bx=points[k]-x,by=points[k+1]-y,bz=points[k+2]-z;
      const det=ax*by-ay*bx;
      if(det>=-1e-6)continue;
      const nx=ay*bz-az0*by,ny=az0*bx-ax*bz;
      const shine=Math.max(0,(.34*nx-.51*ny-.78*det)/Math.hypot(nx,ny,det));
      const re=data[2*id],im=data[2*id+1],abs=modeName==='Magnitude';
      const mag=Math.hypot(re,im), instant=Math.cos(t)*re-Math.sin(t)*im;
      const sig=abs?scale(mag):.5+.5*Math.sign(instant)*scale(Math.abs(instant));
      const idx=(abs?0:256)+Math.round(Math.min(1,Math.max(0,sig))*(abs?255:256));
      let red=ramp[idx*3],green=ramp[idx*3+1],blue=ramp[idx*3+2];
      const lines=modeName==='Mesh';
      if(lines){const light=lighting.checked ? .7+.36*shine : 1;red=169*light;green=189*light;blue=208*light}
      else if(lighting.checked){
        const light=.52+.57*shine;
        red=light*red+4;green=light*green+8;blue=light*blue+12;
      }
      const top=Math.max(0,Math.ceil(y+Math.min(0,ay,by)));
      const end=Math.min(h-1,Math.floor(y+Math.max(0,ay,by)));
      const left=Math.max(0,Math.ceil(x+Math.min(0,ax,bx)));
      const right=Math.min(w-1,Math.floor(x+Math.max(0,ax,bx)));
      const ra=Math.hypot(bx,by)*1.05/-det, rb=Math.hypot(ax,ay)*1.05/-det, rc=Math.hypot(ax-bx,ay-by)*1.05/-det;
      for(let row=top;row<=end;row++)for(let col=left;col<=right;col++){
        const u=(by*(col-x)-bx*(row-y))/det,v=(ax*(row-y)-ay*(col-x))/det;
        if(u<0||v<0||u+v>1)continue;
        const index=row*w+col,depth=z+u*az0+v*bz;
        if(depth<=zbuf[index])continue;
        zbuf[index]=depth;faceIndex[index]=id;
        const fac=lines&&(u<ra||v<rb||1-u-v<rc) ? .16 : 1;
        pix[index*4]=fac<1?23:red;pix[index*4+1]=fac<1?49:green;pix[index*4+2]=fac<1?73:blue;
      }
    }
    if(lighting.checked && topView && modeName!=='Mesh'){
      // Shade real occlusion edges where neighbouring pixels span a depth step.
      for(let i=w+1;i<w*(h-1)-1;i++){
        if(faceIndex[i]<0)continue;
        const step=zbuf[i]-Math.min(zbuf[i-1],zbuf[i+1],zbuf[i-w],zbuf[i+w]);
        if(step>3){pix[4*i]*=.42;pix[4*i+1]*=.42;pix[4*i+2]*=.42}
      }
    }
    // Mark silhouette pixels outside the sampled surface. Keep the data colours intact.
    const unit=w/Math.max(1,canvas.clientWidth);
    const radius=Math.max(1,Math.round(unit));
    const crease=(i,j)=>{
      const a=3*faceIndex[i],b=3*faceIndex[j];
      if(a===b||b<0)return false;
      if(s.model==='t1')return Math.abs(zbuf[i]-zbuf[j])>.035*s.span*f;
      const n=normalTable;
      return Math.abs(zbuf[i]-zbuf[j])>(s.model==='wells' ? depthStep : .023*s.span*f) ||
        (n[a]*n[b]+n[a+1]*n[b+1]+n[a+2]*n[b+2])<.57;
    };
    const edgeWidth=Math.max(1,Math.round(unit*.68));
    const depthStep=.023*s.span*f*edgeWidth;
    for(let y=2*radius;y<h-2*radius;y++)for(let x=2*radius;x<w-2*radius;x++){
      const i=y*w+x;
      if(faceIndex[i]>=0){
        if(modeName!=='Mesh'&&(crease(i,i+edgeWidth)||crease(i,i+w*edgeWidth))){
          if(s.model==='t1'){pix[4*i]=25;pix[4*i+1]=40;pix[4*i+2]=57}
          else{pix[4*i]=147;pix[4*i+1]=175;pix[4*i+2]=197}
        }
        continue;
      }
      const edge=d=>faceIndex[i+d]>=0||faceIndex[i-d]>=0||faceIndex[i+w*d]>=0||faceIndex[i-w*d]>=0;
      if(edge(radius)){pix[4*i]=8;pix[4*i+1]=17;pix[4*i+2]=31}
      else if(edge(2*radius)){pix[4*i]=210;pix[4*i+1]=223;pix[4*i+2]=234}
    }
    ctx.putImageData(buf,0,0);
    if(focused>=0){
      describe(focused);
      let mx=0,my=0,count=0;
      for(let i=0;i<faceIndex.length;i++){
        if(faceIndex[i]!==focused)continue;
        mx+=i%w;my+=Math.floor(i/w);count++;
      }
      if(count){
        mx/=count;my/=count;
        let best=Infinity, target=-1;
        for(let i=0;i<faceIndex.length;i++){
          if(faceIndex[i]!==focused)continue;
          const dist=(i%w-mx)**2+(Math.floor(i/w)-my)**2;
          if(dist<best){best=dist;target=i}
        }
        mx=target%w+.5;my=Math.floor(target/w)+.5;
        ctx.beginPath();ctx.arc(mx,my,8*unit,0,Math.PI*2);
        ctx.lineWidth=4*unit;ctx.strokeStyle='#000';ctx.stroke();
        ctx.lineWidth=2*unit;ctx.strokeStyle='#fff';ctx.stroke();
      }else info.textContent+='    Out of view';
      const parts=info.textContent.split(/ {4}/);
      info.replaceChildren();
      for(const part of parts){
        if(info.childNodes.length)info.append(' ');
        const item=document.createElement('span');
        item.style.whiteSpace='nowrap';
        item.textContent=part;
        info.append(item);
      }
    }
  }
  function pick(event){
    const box=canvas.getBoundingClientRect();
    let i=Math.floor(w*(event.clientX-box.left)/box.width);
    let j=Math.floor(h*(event.clientY-box.top)/box.height);
    if(i>=0&&i<w&&j>=0&&j<h&&faceIndex[w*j+i]>=0){focused=faceIndex[w*j+i];draw()}
  }
  canvas.addEventListener('pointerdown',event=>{
    canvas.setPointerCapture(event.pointerId);
    start=[event.clientX,event.clientY,az,el,false];
  });
  canvas.addEventListener('pointermove',e=>{
    if(!start)return;
    if(!start[4] && Math.hypot(e.clientX-start[0],e.clientY-start[1])<4)return;
    start[4]=true;
    az=start[2]+(e.clientX-start[0])*.012;el=start[3]+(e.clientY-start[1])*.012;
    draw();
  });
  canvas.addEventListener('pointerup',event=>{
    if(start&&!start[4])pick(event);
    start=null;
  });
  indexBox.addEventListener('change',()=>{
    const id=indexBox.valueAsNumber;
    if(!Number.isInteger(id)||id<0||id>=faces.length/3){indexBox.value=focused<0?'':focused;return}
    focused=id;draw();
  });
  for(const kind of ['lostpointercapture','pointercancel'])canvas.addEventListener(kind,()=>start=null);
  canvas.addEventListener('keydown',e=>{
    if(!['ArrowUp','ArrowRight','ArrowDown','ArrowLeft'].includes(e.key))return;
    e.preventDefault();
    az+=(e.key==='ArrowRight'?1:e.key==='ArrowLeft'?-1:0)*.18;
    el+=(e.key==='ArrowDown'?1:e.key==='ArrowUp'?-1:0)*.18;
    draw();
  });
  for(const node of [select,mode,phase,lighting])node.addEventListener('input',draw);
  get('button').addEventListener('click',()=>{
    az=0;el=s.model==='wells'? .59 : 0;topView=false;defaults();focused=-1;indexBox.value='';
    info.textContent='Select a triangle to read its magnitude and phase.';draw();
  });
  get('.plan').addEventListener('click',()=>{az=el=0;topView=true;draw()});

  const cycle=get('.cycle');
  if(cycle){
    let timer;
    function stop(){
      clearInterval(timer);
      timer=null;
      cycle.setAttribute('aria-pressed','false');
      cycle.textContent='Play three poses';
    }
    cycle.onclick=()=>{
      if(timer){stop();return}
      cycle.setAttribute('aria-pressed','true');
      cycle.textContent='Pause poses';
      const sequence=[0,4,0,8];
      let pos=sequence.indexOf(4*Math.floor(+select.value/4));
      const incidence=+select.value%4;
      const step=()=>{
        pos=(pos+1)%4;
        select.value=sequence[pos]+incidence;
        draw();
      };
      step();timer=setInterval(step,1250);
    };
    select.addEventListener('input',stop);
    get('button').addEventListener('click',stop);
    canvas.addEventListener('pointerdown',stop);
    indexBox.addEventListener('input',stop);
    document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
  }
  draw();
  new ResizeObserver(draw).observe(canvas);
  root.dataset.ready='true';
})();
