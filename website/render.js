// Orthographic rasterizer with a depth buffer. Cache the projection while the source moves.
window.models = {};
const Surface = (function(){
  const pi=Math.PI, clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  function unpack(str,Type) {
    const b=atob(str), bytes=new Uint8Array(b.length);
    for(let i=0;i<b.length;i++)bytes[i]=b.charCodeAt(i);
    return new Type(bytes.buffer);
  }
  function palette(stops) {
    const result=new Uint8ClampedArray(1024*3);
    for(let i=0;i<1024;i++) {
      const t=i/1023*(stops.length-1), j=Math.min(stops.length-2,t|0);
      for(let c=0;c<3;c++)result[3*i+c]=stops[j][c]+(stops[j+1][c]-stops[j][c])*(t-j);
    }
    return result;
  }
  const heat=palette([[24,11,65],[50,23,133],[85,30,182],[152,25,160],[211,27,105],[247,54,49],[255,109,19],[255,176,39],[255,237,129]]);
  const diverge=palette([[42,21,113],[92,74,173],[153,159,208],[245,244,247],[255,184,110],[248,101,23],[180,37,14]]);
  const amber=palette([[36,45,59],[92,104,118],[161,173,184],[216,220,224],[250,219,176],[255,155,52],[251,88,8],[184,46,4]]);
  function data(m,run){
    const shape=m.poses?.[run.shape]||m;
    if(shape.geo)return shape.geo;
    const v=unpack(shape.v,Float32Array), f=unpack(shape.f,Uint16Array), ao=unpack(shape.ao,Uint8Array);
    const base=new Float32Array(v.length), normals=new Float32Array(f.length),neighbors=[];
    const dot=(i,j)=>normals[i]*normals[j]+normals[i+1]*normals[j+1]+normals[i+2]*normals[j+2];
    for(let i=0;i<v.length;i+=3){
      for(let k=0;k<3;k++) for(let j=0;j<3;j++)base[i+k]+=m.r[k][j]*(v[i+j]-m.o[j]);
      neighbors.push([]);
    }
    for(let i=0;i<f.length;i+=3){
      const a=f[i]*3,b=f[i+1]*3,c=f[i+2]*3;
      let u=base[b]-base[a],v1=base[b+1]-base[a+1],w=base[b+2]-base[a+2];
      let x=base[c]-base[a],y=base[c+1]-base[a+1],z=base[c+2]-base[a+2];
      let nx=v1*z-w*y,ny=w*x-u*z,nz=u*y-v1*x,l=Math.hypot(nx,ny,nz)||1;
      normals.set([nx/l,ny/l,nz/l],i);
      for(let j=i;j<i+3;j++)neighbors[f[j]].push(j);
    }
    // Keep sharp edges separate when smoothing the display. Probe values stay per triangle.
    const smoothNormals=new Float32Array(f.length*3), ambient=new Float32Array(f.length);
    const stencil=[];
    for(let j=0;j<f.length;j++){
      const i=j-j%3, nearby=neighbors[f[j]].filter(t=>dot(i,t-t%3)>.80);
      let x=0,y=0,z=0,sum=0;
      for(const t of nearby){
        const b=t-t%3;
        x+=normals[b];y+=normals[b+1];z+=normals[b+2];sum+=ao[t];
      }
      let l=Math.hypot(x,y,z)||1;
      smoothNormals.set([x/l,y/l,z/l],3*j);
      ambient[j]=(.45*ao[j]+.55*sum/nearby.length)/255;
      stencil.push(nearby.map(t=>Math.floor(t/3)));
    }
    return shape.geo={base,f,smoothNormals,ambient,stencil};
  }
  class Viewer {
    constructor(canvas,m,i,thumb=false) {
      this.c=canvas;this.ctx=canvas.getContext('2d');this.m=m;this.thumb=thumb;
      this.mode='pressure';this.lit=true;this.phase=0;this.flat=false;this.zoom=1;this.az=this.el=0;
      this.tones='heat';this.focus=-1;this.pickRun(i);
    }
    pickRun(i){
      const run=this.m.runs[i];this.i=i;
      this.p=run.field||(run.field=unpack(run.pressure,Float32Array));
      const g=data(this.m,run);
      if(this.g!==g){this.g=g;this.dirty=true;this.focus=-1}
    }
    reset(){this.zoom=1;this.az=0;this.el=this.m.model==='wells'?.51:0;this.dirty=true}
    project(){
      const c=this.c,w=c.width,h=c.height,g=this.g;
      const ca=Math.cos(this.az),sa=Math.sin(this.az),ce=Math.cos(this.el),se=Math.sin(this.el);
      const rot=(x,y,z)=>[ca*x+sa*z,ce*y-se*(-sa*x+ca*z),se*y+ce*(-sa*x+ca*z)];
      const f=g.f,b=g.base,pos=new Float32Array(b.length),light=new Float32Array(f.length);
      let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
      for(let i=0;i<b.length;i+=3){
        const [x,y,z]=rot(b[i],b[i+1],b[i+2]);
        pos.set([x,-y,z],i);
        x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,-y);y1=Math.max(y1,-y);
      }
      this.orbit=[];
      if(this.hero){
        for(let i=0;i<72;i++){
          const t=i*pi/36,x=.109*Math.cos(t),y=.109*Math.sin(t),z=.012;
          const v=this.m.r.map(row=>row[0]*(x-this.m.o[0])+row[1]*(y-this.m.o[1])+row[2]*(z-this.m.o[2]));
          const r=rot(...v);
          this.orbit.push([r[0],-r[1]]);
          x0=Math.min(x0,r[0]);x1=Math.max(x1,r[0]);y0=Math.min(y0,-r[1]);y1=Math.max(y1,-r[1]);
        }
      }
      const pad=this.hero?10*w/c.clientWidth:0;
      const scale=this.zoom*Math.min((w-2*pad)/(x1-x0),(h-2*pad)/(y1-y0))*(this.thumb?.81:this.hero?1:.86);
      const cx=(x0+x1)*.5,cy=(y0+y1)*.5;
      const sx=x=>w*.5+(x-cx)*scale, sy=y=>h*.5+(y-cy)*scale;
      this.orbit=this.orbit.map(([x,y])=>[sx(x),sy(y)]);
      for(let i=0;i<b.length;i+=3){
        pos[i]=sx(pos[i]);pos[i+1]=sy(pos[i+1]);
      }
      for(let j=0;j<f.length;j++){
        const n=g.smoothNormals,i=3*j;
        const [x,y,z]=rot(n[i],n[i+1],n[i+2]);
        const diff=Math.max(0,-.4*x+.55*y+.73*z);
        light[j]=(.55+.45*diff+.085*(1-Math.max(0,z))+.06*Math.max(0,x))*(.39+.68*Math.sqrt(g.ambient[j]));
      }
      const pixels=w*h;
      const ids=new Int32Array(pixels).fill(-1),zbuf=new Float32Array(pixels).fill(-1e6);
      const U=new Float32Array(pixels),V=new Float32Array(pixels),L=new Float32Array(pixels),E=new Uint8Array(pixels);
      const ratio=w/Math.max(c.clientWidth,1);
      for(let i=0;i<f.length;i+=3){
        const a=f[i]*3,b=f[i+1]*3,d=f[i+2]*3;
        const x=pos[d],y=pos[d+1],z=pos[d+2],ax=pos[a]-x,ay=pos[a+1]-y,az=pos[a+2]-z;
        const bx=pos[b]-x,by=pos[b+1]-y,bz=pos[b+2]-z,det=ax*by-bx*ay;
        if(det>=-1e-8)continue;
        const xStart=Math.max(0,Math.ceil(x+Math.min(0,ax,bx))),xEnd=Math.min(w-1,Math.floor(x+Math.max(0,ax,bx)));
        const yStart=Math.max(0,Math.ceil(y+Math.min(0,ay,by))),yEnd=Math.min(h-1,Math.floor(y+Math.max(0,ay,by)));
        const eu=-det/Math.hypot(bx,by),ev=-det/Math.hypot(ax,ay),ed=-det/Math.hypot(ax-bx,ay-by);
        for(let Y=yStart;Y<=yEnd;Y++)for(let X=xStart;X<=xEnd;X++){
          const u=((X-x)*by-(Y-y)*bx)/det,v=((Y-y)*ax-(X-x)*ay)/det;
          if(u<0||v<0||u+v>1)continue;
          const p=Y*w+X,depth=z+az*u+bz*v;
          if(zbuf[p]>depth)continue;
          zbuf[p]=depth;ids[p]=i;U[p]=u;V[p]=v;
          L[p]=light[i]*u+light[i+1]*v+light[i+2]*(1-u-v);
          E[p]=255*clamp(.93-Math.min(u*eu,v*ev,(1-u-v)*ed)/ratio,0,1);
        }
      }
      this.buffers={ids,U,V,L,E,img:this.ctx.createImageData(w,h)};
      this.dirty=false;
    }
    render(){
      const canvas=this.c;
      if(!canvas.clientWidth)return;
      const density=this.thumb?1.6:Math.min(2.35,Math.max(1.65,window.devicePixelRatio)),max=this.thumb?750:1630;
      const ratio=Math.min(density,max/Math.max(canvas.clientWidth,canvas.clientHeight));
      const w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
      if(!h||!w)return;
      if(w!==canvas.width||h!==canvas.height){canvas.width=w;canvas.height=h;this.dirty=true}
      if(this.dirty)this.project();
      const {ids,U,V,L,E,img}=this.buffers,rgba=img.data;
      const {f,stencil}=this.g, data=this.p,instant=this.mode==='instant';
      const amp=new Float32Array(f.length/3),field=new Float32Array(f.length);
      const limit=this.limit(), compress=['reflection','wells'].includes(this.m.model),phi=this.phase*pi/180;
      const palette=instant?diverge:this.tones==='amber'?amber:heat;
      for(let j=0;j<amp.length;j++){
        let a=data[2*j],b=data[2*j+1],q=instant?a*Math.cos(phi)-b*Math.sin(phi):Math.hypot(a,b);
        amp[j]=q;
      }
      for(let i=0;i<field.length;i++){
        let sum=0;
        for(let j of stencil[i])sum+=amp[j];
        const raw=amp[(i/3)|0],val=this.flat?raw:.12*raw+.88*sum/stencil[i].length;
        const result=compress?Math.asinh(val)/Math.asinh(limit):val/limit;
        field[i]=instant?.5+result*.5:result;
      }
      const mesh=this.mode==='mesh',split=this.mode==='split',bright=this.lit,active=this.focus*3;
      for(let p=0;p<ids.length;p++){
        const i=ids[p];if(i<0)continue;
        const k=4*p,u=U[p],v=V[p];
        const value=field[i]*u+field[i+1]*v+field[i+2]*(1-u-v);
        const j=3*clamp((value*1023+.5)|0,0,1023);
        const l=L[p],s=bright?.12+.92*l:1;
        if(mesh||(split&&p%w < w*.432+(p/w-h*.5)*.21)){
          const a=(1-.72*E[p]/255)*l;
          rgba[k]=232*a+6;rgba[k+1]=236*a+9;rgba[k+2]=244*a+12;
        }else{
          rgba[k]=palette[j]*s;rgba[k+1]=palette[j+1]*s;rgba[k+2]=palette[j+2]*s;
        }
        if(active===i&&E[p]>50){rgba[k]=0;rgba[k+1]=0;rgba[k+2]=0}
        rgba[k+3]=255;
      }
      this.ctx.putImageData(img,0,0);
      if(this.hero&&this.orbit.length){
        const ctx=this.ctx;
        ctx.save();ctx.globalCompositeOperation='destination-over';
        ctx.strokeStyle='#838694';ctx.lineWidth=ratio*.9;ctx.setLineDash([2*ratio,4*ratio]);ctx.beginPath();
        this.orbit.forEach(([x,y])=>ctx.lineTo(x,y));ctx.closePath();ctx.stroke();
        ctx.restore();
        const [x,y]=this.orbit[this.i];
        ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(.5*h-y,.5*w-x));ctx.scale(ratio,ratio);
        ctx.fillStyle='#ff5a0a';ctx.strokeStyle='white';ctx.lineWidth=2;
        ctx.beginPath();ctx.arc(0,0,7,0,2*pi);ctx.fill();ctx.stroke();
        ctx.beginPath();ctx.moveTo(11,-5);ctx.lineTo(20,0);ctx.lineTo(11,5);ctx.fill();ctx.restore();
      }
      if(this.thumb)this.buffers=null;
    }
    limit(){return this.m.model==='reflection'&&this.i>1?this.m.pointLimit:this.m.limit}
    hit(e){
      const r=this.c.getBoundingClientRect(),x=(e.clientX-r.left)*this.c.width/r.width,y=(e.clientY-r.top)*this.c.height/r.height;
      return Math.floor(this.buffers.ids[(y|0)*this.c.width+(x|0)]/3);
    }
    attach(onpick,onstart){
      let last=null;
      const c=this.c;
      c.onpointerdown=e=>{
        if(e.button!==0)return;
        onstart();c.setPointerCapture(e.pointerId);last={x:e.clientX,y:e.clientY,a:this.az,b:this.el};
      };
      c.onpointermove=e=>{
        if(!last)return;
        const dx=e.clientX-last.x,dy=e.clientY-last.y;
        last.drag=last.drag||Math.hypot(dx,dy)>4;
        if(!last.drag)return;
        this.az=last.a+dx*.009;this.el=last.b-dy*.009;this.dirty=true;
        if(!this.frame)this.frame=requestAnimationFrame(()=>{this.frame=null;this.render()});
      };
      c.onpointercancel=()=>last=null;
      c.onpointerup=e=>{if(last&&!last.drag)onpick(this.hit(e));last=null};
      c.onkeydown=e=>{
        if(!e.key.startsWith('Arrow'))return;
        onstart();e.preventDefault();this.az+=.12*((e.key==='ArrowRight')-(e.key==='ArrowLeft'));
        this.el+=.12*((e.key==='ArrowDown')-(e.key==='ArrowUp'));this.dirty=true;this.render()
      }
    }
  }
  return Viewer
})();
