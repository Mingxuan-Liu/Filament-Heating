// Dependency-free WebGL2 ray caster. Never sends data to an external service.
const $ = id => document.getElementById(id);
const canvas = $('volume');
const gl = canvas.getContext('webgl2', {alpha:false, antialias:false});
function fail(error) { $('error').style.display='block'; $('error').textContent=String(error); $('status').textContent='Viewer unavailable'; }
const vertex = `#version 300 es
in vec2 position; out vec2 uv;
void main(){ uv=position; gl_Position=vec4(position,0.,1.); }`;
const fragment = `#version 300 es
precision highp float; precision highp sampler3D;
in vec2 uv; out vec4 color;
uniform sampler3D volume,heatingVolume; uniform sampler2D lut;
uniform vec3 eye,right,up,halfBox,bg; uniform vec4 enabled; uniform vec2 enabledHeating;
uniform float aspect,scale,unitDistance,cutFraction; uniform int steps;
void main(){
 vec3 ro=eye+scale*(right*uv.x*aspect+up*uv.y), rd=normalize(-eye);
 vec3 inverse=1./(rd+vec3(1.e-9));
 vec3 ta=(-halfBox-ro)*inverse, tb=(halfBox-ro)*inverse;
 vec3 tmin=min(ta,tb),tmax=max(ta,tb);
 float entry=max(max(tmin.x,tmin.y),tmin.z), finish=min(min(tmax.x,tmax.y),tmax.z);
 if(finish<=max(entry,0.)){color=vec4(bg,1.);return;}
 float dt=(finish-entry)/float(steps); vec4 acc=vec4(0.);
 for(int i=0;i<768;i++){
  if(i>=steps || acc.a>.995)break;
  vec3 p=(ro+(entry+(float(i)+.5)*dt)*rd)/(2.*halfBox)+.5;
  if(p.x>cutFraction)continue;
  vec4 sampleValue=texture(volume,p);
  vec2 heatingValue=texture(heatingVolume,p).rg;
  vec3 rgb=vec3(0.); float sigma=0.;
  for(int f=0;f<6;f++){
   float strength=f<4?enabled[f]:enabledHeating[f-4];
   if(strength<=0.)continue;
   float q=f<4?sampleValue[f]:heatingValue[f-4]; if(q<.5/255.)continue;
   float u=clamp((q*255.-1.)/254.,0.,1.);
   float at=u*255., lower=floor(at);
   vec4 c=mix(texelFetch(lut,ivec2(int(lower),f),0),texelFetch(lut,ivec2(min(int(lower)+1,255),f),0),fract(at));
   float s=-log(max(1.-c.a,.001))*strength; rgb+=s*c.rgb; sigma+=s;
  }
  if(sigma>0.){float a=1.-exp(-sigma*dt/unitDistance);acc.rgb+=(1.-acc.a)*a*rgb/sigma; acc.a+=(1.-acc.a)*a;}
 }
 // Keep the full-domain border visible even while cutting away volume.
 vec3 nearPoint=abs((ro+entry*rd)/halfBox);
 float edge=0.;
 if((nearPoint.x>.992&&nearPoint.y>.992)||(nearPoint.x>.992&&nearPoint.z>.992)||(nearPoint.y>.992&&nearPoint.z>.992))edge=.55;
 color=vec4(mix(acc.rgb+(1.-acc.a)*bg,vec3(.40,.48,.57),edge),1.);
}`;
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
async function json(path){const r=await fetch(path);if(!r.ok)throw Error(`${path}: HTTP ${r.status}`);return r.json();}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function norm(a){const l=Math.hypot(...a);return a.map(v=>v/l);}
function interp(points,x,col){if(x<=points[0][0])return points[0][col];for(let i=1;i<points.length;i++)if(x<=points[i][0]){let t=(x-points[i-1][0])/(points[i][0]-points[i-1][0]);return points[i-1][col]*(1-t)+points[i][col]*t;}return points.at(-1)[col];}

async function start(){
 if(!gl)throw Error('This viewer requires WebGL2. Enable browser hardware acceleration or try a recent browser.');
 const [meta,style]=await Promise.all([json('manifest.json'),json('style.json')]);
 if(style.fields.length!==6 || style.fields.some(f=>!meta.fields.includes(f.key)))throw Error('This viewer needs a six-field export including saved Ohmic and viscous heating. Re-export the snapshot.');
 const n=meta.web_size;
 if(n>gl.getParameter(gl.MAX_3D_TEXTURE_SIZE))throw Error('This GPU cannot hold the web volume.');
 const program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,vertex));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fragment));gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
 const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
 const pos=gl.getAttribLocation(program,'position');gl.enableVertexAttribArray(pos);gl.vertexAttribPointer(pos,2,gl.FLOAT,false,0,0);
 const loc=name=>gl.getUniformLocation(program,name);
 const packed=new Uint8Array(n*n*n*4), packedHeating=new Uint8Array(n*n*n*2), layers=[];
 for(let q=0;q<style.fields.length;q++){
  const f=style.fields[q]; $('status').textContent=`Loading ${f.title.toLowerCase()} (${q+1}/${style.fields.length})…`;
  const response=await fetch(`${f.key}.f32`);if(!response.ok)throw Error(`Volume download failed: ${response.status}`);
  const bytes=await response.arrayBuffer();if(bytes.byteLength!==n*n*n*4)throw Error(`Wrong volume size for ${f.key}`);
  if(crypto.subtle){const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(b=>b.toString(16).padStart(2,'0')).join('');if(hash!==meta.web_sha256[f.key])throw Error(`Checksum mismatch: ${f.title}`);}
  const data=new DataView(bytes), [lo,hi]=f.range;
  for(let i=0;i<n*n*n;i++){let x=data.getFloat32(i*4,true);if(!Number.isFinite(x))throw Error('Invalid volume sample');const v=x<-90?0:1+Math.round(254*Math.max(0,Math.min(1,(x-lo)/(hi-lo))));if(q<4)packed[4*i+q]=v;else packedHeating[2*i+q-4]=v;}
  const row=document.createElement('div');row.className='layer';
  const toggle=document.createElement('label');toggle.className='toggle';const input=document.createElement('input');input.type='checkbox';input.checked=f.key==='halpha';toggle.append(input,document.createTextNode(f.title));
  const unit=document.createElement('div');unit.className='unit';unit.textContent=f.label;
  const ramp=document.createElement('div');ramp.className='ramp';ramp.style.background='linear-gradient(to right,'+f.rgb.map(p=>`rgb(${p.slice(1).map(v=>Math.round(v*255)).join(',')}) ${100*(p[0]-lo)/(hi-lo)}%`).join(',')+')';
  const ticks=document.createElement('div');ticks.className='ticks';for(let v of [lo,(lo+hi)/2,hi]){let e=document.createElement('span');e.textContent=String(v);ticks.append(e);}
  const opacity=document.createElement('label');opacity.className='opacity';opacity.append(document.createTextNode('Opacity'));const slider=document.createElement('input');slider.type='range';slider.min=0;slider.max=3;slider.step=.05;slider.value=1;slider.setAttribute('aria-label',f.title+' opacity');opacity.append(slider);
  row.append(toggle,unit,ramp,ticks,opacity);$('layers').append(row);layers.push({input,slider,row});
 }
 const tex=gl.createTexture();gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_3D,tex);
 gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
 gl.texImage3D(gl.TEXTURE_3D,0,gl.RGBA8,n,n,n,0,gl.RGBA,gl.UNSIGNED_BYTE,packed);
 for(let p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_3D,p,gl.LINEAR);
 for(let p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])gl.texParameteri(gl.TEXTURE_3D,p,gl.CLAMP_TO_EDGE);
 gl.uniform1i(loc('volume'),0);
 const heat=gl.createTexture();gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_3D,heat);
 gl.texImage3D(gl.TEXTURE_3D,0,gl.RG8,n,n,n,0,gl.RG,gl.UNSIGNED_BYTE,packedHeating);
 for(let p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_3D,p,gl.LINEAR);
 for(let p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])gl.texParameteri(gl.TEXTURE_3D,p,gl.CLAMP_TO_EDGE);
 gl.uniform1i(loc('heatingVolume'),2);
 const colors=new Float32Array(256*4*style.fields.length);
 for(let q=0;q<style.fields.length;q++)for(let i=0;i<256;i++){
  let f=style.fields[q],x=f.range[0]+i/255*(f.range[1]-f.range[0]);
  for(let c=0;c<3;c++)colors[4*(q*256+i)+c]=interp(f.rgb,x,c+1);
  colors[4*(q*256+i)+3]=interp(f.opacity,x,1);
 }
 const lut=gl.createTexture();gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,lut);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,256,style.fields.length,0,gl.RGBA,gl.FLOAT,colors);
 for(let p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST);
 for(let p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
 gl.uniform1i(loc('lut'),1);
 const lengths=meta.grid.map((v,i)=>v*meta.spacing_kpc[i]), maxLength=Math.max(...lengths), half=lengths.map(v=>v/maxLength/2);
 gl.uniform3fv(loc('halfBox'),half);gl.uniform3fv(loc('bg'),style.background);
 gl.uniform1f(loc('unitDistance'),style.opacity_unit_box_fraction*Math.min(...lengths)/maxLength);
 $('hud').textContent=`${meta.run} · ${meta.snapshot}\n${lengths.map(v=>v.toFixed(2)).join(' × ')} kpc · t/t_eddy = ${meta.time_eddy.toFixed(3)}`;$('hud').style.whiteSpace='pre-line';
 $('description').textContent=`Source grid: ${meta.grid.join(' × ')}. Interactive display: ${n}³ volume cells; each is the linear volume-weighted mean of ${meta.web_factor.join(' × ')} source cells. This is one fixed snapshot, not a time sequence.`;
 $('sampling').textContent='The GPU display uses 8-bit logarithmic sampling (maximum half-step error: '+Math.max(...style.fields.map(f=>(f.range[1]-f.range[0])/508)).toFixed(3)+' dex inside the color limits), with trilinear interpolation. Values beyond each legend saturate. The downloaded model retains Float32 logs.';
 let az=style.camera.azimuth_deg*Math.PI/180, el=style.camera.elevation_deg*Math.PI/180, zoom=style.camera.web_parallel_scale_box_fraction ?? style.camera.parallel_scale_box_fraction;
 let rotating=false, dragging=false, dirty=true, last=0, dragX=0,dragY=0;
 function mode(){for(const l of layers)l.row.classList.toggle('active',l.input.checked);const count=layers.filter(l=>l.input.checked).length;$('mode').textContent=count>1?'Illustrative blend · multiple scalar fields':count===1?'Single field · fixed logarithmic scale':'Select a field to reveal the volume.';dirty=true;}
 for(let l of layers){l.input.onchange=mode;l.slider.oninput=()=>dirty=true;}mode();
 $('quality').onchange=()=>dirty=true;
 $('cut').oninput=()=>{const f=Number($('cut').value)/100;const label=f===1?'Full box':`Cutaway · x1 ≤ ${(meta.origin_kpc[0]+f*lengths[0]).toFixed(2)} kpc`;$('cut-label').textContent=label;dirty=true;};
 $('rotate').onclick=()=>{rotating=!rotating;$('rotate').textContent=rotating?'Ⅱ Pause':'▶ Rotate';$('rotate').setAttribute('aria-pressed',String(rotating));};
 $('reset').onclick=()=>{az=style.camera.azimuth_deg*Math.PI/180;el=style.camera.elevation_deg*Math.PI/180;zoom=style.camera.web_parallel_scale_box_fraction ?? style.camera.parallel_scale_box_fraction;$('cut').value=100;$('cut').oninput();dirty=true;};
 $('clear').onclick=()=>{layers.forEach(l=>l.input.checked=false);mode();};
 canvas.onpointerdown=e=>{dragging=true;dragX=e.clientX;dragY=e.clientY;canvas.setPointerCapture(e.pointerId);};
 canvas.onpointermove=e=>{if(!dragging)return;az-=(e.clientX-dragX)*.006;el=Math.max(-1.4,Math.min(1.4,el+(e.clientY-dragY)*.006));dragX=e.clientX;dragY=e.clientY;dirty=true;};
 canvas.onpointerup=canvas.onpointercancel=()=>{dragging=false;dirty=true;};
 canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.35,Math.min(2.5,zoom*Math.exp(e.deltaY*.001)));dirty=true;},{passive:false});
 canvas.onkeydown=e=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key))return;e.preventDefault();if(e.key==='ArrowLeft')az-=.08;if(e.key==='ArrowRight')az+=.08;if(e.key==='ArrowUp')el=Math.min(1.4,el+.08);if(e.key==='ArrowDown')el=Math.max(-1.4,el-.08);if(['+','='].includes(e.key))zoom=Math.max(.35,zoom*.9);if(e.key==='-')zoom=Math.min(2.5,zoom/ .9);dirty=true;};
 new ResizeObserver(()=>dirty=true).observe(canvas);
 canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();fail('Graphics context lost. Reload this page to restore the volume.');});
 function axes(right,up){const colors=['#b6c9de','#9cafc5','#dce6ef'];let svg='';for(let i=0;i<3;i++){let x=50+right[i]*34,y=50-up[i]*34;svg+=`<line x1="50" y1="50" x2="${x}" y2="${y}" stroke="${colors[i]}"/><text x="${x+4}" y="${y-4}">x${i+1}</text>`;}$('axes').innerHTML=svg;}
 function draw(time){
  if(rotating&&!dragging&&!document.hidden){az+=Math.min((time-last)/1000,.1)*2*Math.PI/45;dirty=true;}last=time;
  if(dirty){
   const ratio=Math.min(devicePixelRatio||1,1.5),w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
   if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}gl.viewport(0,0,w,h);
   const direction=[Math.cos(el)*Math.cos(az),Math.cos(el)*Math.sin(az),Math.sin(el)],right=norm(cross([0,0,1],direction)),up=cross(direction,right);
   gl.uniform3fv(loc('eye'),direction.map(v=>v*3.5));gl.uniform3fv(loc('right'),right);gl.uniform3fv(loc('up'),up);
   const weights=layers.map(l=>l.input.checked?Number(l.slider.value):0);
   gl.uniform1f(loc('aspect'),w/h);gl.uniform1f(loc('scale'),zoom*Math.max(1,h/w));gl.uniform4fv(loc('enabled'),weights.slice(0,4));gl.uniform2fv(loc('enabledHeating'),weights.slice(4));
   gl.uniform1f(loc('cutFraction'),Number($('cut').value)/100);
   gl.uniform1i(loc('steps'),dragging?160:Number($('quality').value));gl.drawArrays(gl.TRIANGLES,0,3);axes(right,up);
   $('status').textContent=`${n}³ display · ${Number($('cut').value)<100?'spatial cutaway · ':''}opacity is illustrative`;
   dirty=false;
  }
  requestAnimationFrame(draw);
 }
 requestAnimationFrame(draw);
}
start().catch(fail);
