const $ = s => document.querySelector(s);
const step = Number(document.body.dataset.step);
$('#theme').value = document.documentElement.dataset.theme || "night";
$('#theme').onchange = e => {
  document.documentElement.dataset.theme = e.target.value;
  try { localStorage.waterTheme=e.target.value } catch {}
};
if (!step) animateWater();
else setupForm();

function setupForm(){
  const form=$('article form'), button=$('article button'), notice=$('#notice'), list=$('dl'), next=$('#next');
  const file=$('input[type=file]');
  let preview;
  function clear(){
    if(step===4) $('#result').hidden=true;
    list.replaceChildren();
    list.hidden=next.hidden=true;
    notice.textContent='';
  }
  if(file) file.onchange=()=>{
    clear();
    const item=file.files[0];
    if(preview) URL.revokeObjectURL(preview);
    $('img').hidden=!item;
    $('.photo svg').style.display=item?'none':'';
    $('.photo b').textContent=item?item.name:'Drop a portrait or browse';
    if(item) $('img').src=preview=URL.createObjectURL(item);
  };
  const row=(key,value)=>{
    const term=document.createElement('dt'), detail=document.createElement('dd');
    term.textContent=key.replaceAll('_',' ');
    detail.textContent=value || '—';
    list.append(term,detail);
    list.hidden=false;
  };
  if(!button)return;
  form.onsubmit=async e=>{
    e.preventDefault();
    clear();
    const body=new FormData(form);
    if(step===3){
      const selected=[...form.querySelectorAll(':checked:enabled')];
      if(!selected.length){notice.textContent='Choose at least one option.';return}
      if(!confirm('Hide '+selected.map(i=>i.parentElement.textContent.trim()).join(' and ')+' for '+$('strong').textContent+'? This setting persists across sessions.'))return;
    }
    const url=['','/recognize','/fetch-person','/unlearn','/verify-forgetting'][step];
    const controls=[...form.querySelectorAll(':enabled')];
    controls.forEach(el=>el.disabled=true);
    notice.textContent=['','Checking portrait…','Looking up record…','Saving…','Checking settings…'][step];
    try{
      const res=await fetch(url,step===2?{cache:'no-store'}:{method:'POST',body});
      const data=await res.json();
      if(!res.ok && !data.message) throw Error();
      const restricted=['Restricted','Removed Successfully','Removed'].includes(data.personal_data);
      if(!data.success){notice.textContent=data.message||'Please try again.';return}
      notice.textContent='';
      if(step===2){
        if(data.found) Object.entries(data.data).forEach(([k,v])=>row(k,v));
        else notice.textContent=data.message;
        $('.skip').hidden=true;
      }else if(step===3){
        form.hidden=true;
        notice.textContent=data.message || 'Restrictions saved.';
        for(const input of form.querySelectorAll(':checked'))row(input.name==='facial'?'Face match':'Personal details','Hidden');
      }else if(step===4){
        if(data.same_person===false){
          notice.textContent='This photo matched a different person. Try another photo of the selected person.';
          return;
        }
        showVerification(data,restricted);
      }else{
        if(!data.forgotten){
          row('Prediction',(data.person||data.prediction).replaceAll('_',' '));
          row('Confidence',Number(data.confidence).toFixed(2)+'%');
        }
        row('Face match',data.forgotten?'Hidden':'Visible');
        row('Personal details',restricted?'Restricted':'Available');
        if(step===1 && data.forgotten){
          notice.textContent='Face match hidden for this portrait.';
          return;
        }
      }
      next.hidden=false;
    }catch{notice.textContent='Could not complete the request. Check the Flask server and try again.'}
    finally{controls.forEach(el=>el.disabled=false)}
  };
}

function animateWater(){
  const canvas=$('canvas'), button=$('#motion');
  const bubbles=portraitBubbles(canvas);
  const gl=canvas.getContext('webgl',{alpha:true,antialias:true});
  let paused=matchMedia('(prefers-reduced-motion: reduce)').matches;
  function fallback(){
    canvas.hidden=true;
    $('.art').classList.add('fallback');
    $('.art').style.animationPlayState=paused?'paused':'running';
  }
  function label(){
    button.textContent='';
    button.classList.toggle('paused',paused);
    button.title=paused?'Play animation':'Pause animation';
    button.setAttribute('aria-label',button.title);
  }
  label();
  function startFallback(){
    let id,last=0,clock=0;
    function tick(now){
      clock+=Math.min(50,now-last)*.0007;last=now;bubbles(clock,0,0);
      if(!paused)id=requestAnimationFrame(tick);
    }
    button.onclick=()=>{paused=!paused;label();cancelAnimationFrame(id);fallback();tick(performance.now())};
    fallback();tick(0);
  }
  if(!gl)return startFallback();
  const program=gl.createProgram();
  function shader(type,source){
    const s=gl.createShader(type);
    gl.shaderSource(s,source);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(program,s);
  }
  try{
    shader(gl.VERTEX_SHADER,`
      attribute vec2 uv;
      uniform vec2 mouse;
      uniform vec3 ball;
      uniform float t;
      varying vec3 N,P;
      mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
      vec3 surface(vec2 v){
        float a=v.x,b=v.y;
        vec2 d=vec2(cos(a),sin(a));
        vec3 n=vec3(d*cos(b),sin(b));
        if(ball.z>0.)return vec3(d*sin(b*.5),-cos(b*.5))*ball.z+vec3(ball.xy,.64);
        float wave=sin(3.*a+t)+.55*cos(5.*a-1.4*t);
        float r=.266+.055*sin(a*2.-t)+.037*wave+.023*sin(4.*b+5.*a+1.2*t)+.012*sin(9.*a-3.*b-t);
        vec3 p=vec3(d*(.535+.045*wave),.148*sin(a*2.+t*.8))+n*r;
        p.yz=rot(.58+.2*cos(t*.8)+mouse.y*.5)*p.yz;
        p.xz=rot(.19*sin(t)+mouse.x*.65)*p.xz;
        p.xy=rot(.82+.17*sin(.6*t))*p.xy;
        return p;
      }
      void main(){
        P=surface(uv);
        N=normalize(cross(surface(uv+vec2(.002,0))-P,surface(uv+vec2(0,.002))-P));
        gl_Position=vec4(P.xy,-P.z,1.);
      }`);
    shader(gl.FRAGMENT_SHADER,`
      precision highp float;
      varying vec3 N,P;
      uniform float t;
      float stripe(float v,float w){return exp(-v*v/(w*w));}
      void main(){
        vec3 n=normalize(N);
        vec3 r=reflect(vec3(0,0,-1),n);
        vec3 q=refract(vec3(0,0,-1),n,.75);
        float f=1.-abs(n.z);
        float a=.52+.42*sin(3.7*P.x-2.*P.y+2.*q.x+t*.54);
        vec3 c=mix(vec3(.025,.86,.98),vec3(.49,.15,.99),a);
        c=mix(c,vec3(1.,.22,.66),smoothstep(.57,1.,.5+.5*sin(P.y*5.+r.x*2.+t*.6))*a);
        float h=r.y+.35*r.x+.19*sin(4.*r.x+P.y*8.+t);
        c*=.29+.49*smoothstep(-.5,.92,r.z)+.36*sin(q.y*7.+3.*P.x-t*.6);
        c+=vec3(.17,.56,.89)*stripe(h+.53,.15);
        c+=vec3(.62,.91,1.)*(stripe(h-.56,.085)+.45*stripe(h-.72,.03))*smoothstep(-.8,.3,r.z);
        c+=vec3(.97,.6,.97)*stripe(r.x-.77+.14*r.y,.07)*smoothstep(-.4,.6,r.y);
        c+=vec3(.5,.88,1.)*(.77*stripe(f-.48,.16)+.8*pow(f,5.));
        c+=vec3(.8,.93,1.)*pow(max(0.,dot(r,normalize(vec3(-.4,.6,.7)))),45.);
        gl_FragColor=vec4(c,.98);
      }`);
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  }catch(e){console.warn(e);return startFallback()}
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  const loc=name=>gl.getUniformLocation(program,name);
  const time=loc('t'),pointer=loc('mouse'),ball=loc('ball');
  const attr=gl.getAttribLocation(program,'uv');
  gl.enableVertexAttribArray(attr);
  function mesh(w,h){
    const points=[],indices=[];
    for(let i=0;i<=w;i++)for(let j=0;j<=h;j++){
      points.push(i*2*Math.PI/w,j*2*Math.PI/h);
      const k=i*(h+1)+j;
      if(i<w&&j<h)indices.push(k,k+h+1,k+1,k+1,k+h+1,k+h+2);
    }
    const v=gl.createBuffer(),index=gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER,v);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(points),gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,index);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(indices),gl.STATIC_DRAW);
    return (x,y,r)=>{
      gl.uniform3f(ball,x,y,r);
      gl.bindBuffer(gl.ARRAY_BUFFER,v);
      gl.vertexAttribPointer(attr,2,gl.FLOAT,false,0,0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,index);
      gl.drawElements(gl.TRIANGLES,indices.length,gl.UNSIGNED_SHORT,0);
    };
  }
  const ring=mesh(200,96),drop=mesh(40,32);
  let tx=0,ty=0,x=0,y=0,t=0,last=0,id;
  canvas.onpointermove=e=>{
    const b=canvas.getBoundingClientRect();
    tx=(e.clientX-b.left)/b.width*2-1;ty=(e.clientY-b.top)/b.height*2-1;
  };
  canvas.onpointerleave=canvas.onpointercancel=()=>{tx=ty=0};
  function draw(now){
    t+=Math.min(50,now-last)*.0007;last=now;
    x+=(tx-x)*.08;y+=(ty-y)*.08;
    bubbles(t,x,y);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(time,t);gl.uniform2f(pointer,x,y);
    ring(0,0,0);
    [[-.61,.55,.053],[-.43,.74,.036],[.67,-.54,.065],[.82,-.3,.046],[-.8,-.26,.036],[.76,.52,.052],[.54,-.76,.026]].forEach(([a,b,r],i)=>{
      drop(a+.044*Math.sin(t+i*2)+x*.07,b+.057*Math.cos(t*1.25+i)-y*.06,r);
    });
    if(!paused)id=requestAnimationFrame(draw);
  }
  button.onclick=()=>{paused=!paused;label();cancelAnimationFrame(id);if(!paused)draw(performance.now())};
  draw(0);
}

// The glow follows the pointer along the edge and across each glass highlight.
for(const bar of document.querySelectorAll('header,footer')){
  bar.addEventListener('pointermove',event=>{
    if(event.pointerType==='touch'||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
    bar.style.setProperty('--beam',event.clientX-bar.getBoundingClientRect().left+'px');
    const link=event.target.closest('a');
    if(link){
      const box=link.getBoundingClientRect();
      link.style.setProperty('--spot',100*(event.clientX-box.left)/box.width+'%');
    }
  });
}

// Draw the 25 fictional portraits once, with a glass rim and curved reflections.
function portraitBubbles(canvas){
  const sky=document.createElement('canvas'),ctx=sky.getContext('2d');
  sky.className='portrait-field';
  sky.setAttribute('aria-hidden','true');
  document.querySelector('main').append(sky);
  const atlas=new Image(),photos=[];
  const {cos,sin,PI}=Math, tau=2*PI;
  const random=n=>{const a=sin(n*79.145+14)*5933;return a-Math.floor(a)};
  const clamp=n=>Math.max(0,Math.min(1,n));
  function portrait(i){
    const tile=document.createElement('canvas');tile.width=tile.height=144;
    const p=tile.getContext('2d');
    p.translate(72,72);
    p.beginPath();p.arc(0,0,66,0,tau);p.clip();
    const w=atlas.width/5,h=atlas.height/5;
    p.drawImage(atlas,i%5*w+2,Math.floor(i/5)*h+2,w-4,h-4,-67,-66,134,134);
    const edge=p.createRadialGradient(0,0,20,0,0,66);
    for(const [stop,color] of [[0,'#61bbff00'],[.56,'#33e5ff20'],[.78,'#04258188'],[.93,'#50e3ff8a'],[1,'#d5ffff']])edge.addColorStop(stop,color);
    p.fillStyle=edge;p.fillRect(-68,-68,136,136);
    p.lineCap='round';
    for(const [start,end,r,width,color] of [[3.65,4.55,56,6,'#ffffffee'],[.45,1.53,59,4,'#f0bfff'],[5.6,6,61,3,'#aefeff']]){
      p.beginPath();p.arc(0,0,r,start,end);p.strokeStyle=color;p.lineWidth=width;p.stroke();
    }
    p.fillStyle='white';p.beginPath();p.arc(-38,-29,5,0,tau);p.fill();
    return tile;
  }
  let W,H,box,area,top,bottom,count,clock=0,mx=0,my=0;
  function measure(){
    box=(canvas.hidden?canvas.parentElement:canvas).getBoundingClientRect();
    area=document.querySelector('main section').getBoundingClientRect();
    top=document.querySelector('header').getBoundingClientRect().bottom;
    bottom=document.querySelector('footer').getBoundingClientRect().top;
    render(clock,mx,my);
  }
  function resize(){
    W=innerWidth;H=innerHeight;
    count=Math.min(72,Math.max(26,Math.round(W*H/20400)));
    const ratio=Math.min(devicePixelRatio,1.5);
    sky.width=W*ratio;sky.height=H*ratio;
    ctx.setTransform(ratio,0,0,ratio,0,0);measure();
  }
  // Follow the same rotating centerline as the liquid mesh at launch.
  function source(a,t,x,y){
    const radius=.55+.045*(sin(3*a+t)+.55*cos(5*a-1.4*t));
    let X=cos(a)*radius,Y=sin(a)*radius,Z=.148*sin(2*a+t*.8);
    const rotate=(u,v,q)=>[u*cos(q)-v*sin(q),v*cos(q)+u*sin(q)];
    [Y,Z]=rotate(Y,Z,.58+.2*cos(.8*t)+y*.5);
    [X,Z]=rotate(X,Z,.19*sin(t)+x*.65);
    return rotate(X,Y,.82+.17*sin(.6*t));
  }
  function render(t,x,y){
    clock=t;mx=x;my=y;
    if(!photos.length)return;
    ctx.clearRect(0,0,W,H);
    const cx=box.left+box.width/2,cy=box.top+box.height/2;
    for(let i=0;i<count;i++){
      const life=5.6+2.8*random(i+50),phase=t/life+(i*.618034)%1;
      const u=phase%1,id=i+Math.floor(phase)*count;
      const a=tau*random(id+1);
      const [sx,sy]=source(a,t-u*life,x,y);
      const startX=cx+sx*box.width*.5,startY=cy-sy*box.height*.5;
      const endX=W*(.015+.97*random(id+130)**1.45);
      const endY=H*(.02+.96*random(id+90));
      const k=1-(1-u)**2.15;
      const drift=sin(u*PI);
      const X=startX+(endX-startX)*k+drift*(sin(t*1.6+i)*22+x*33);
      const Y=startY+(endY-startY)*k-drift*(H*.12+14*cos(i+t)+y*20);
      const pop=clamp((u-.905)/.095);
      const r=(W<780?9:12)*(1+1.15*random(id+28))*clamp(u*14)*(1+.055*sin(5*t+i));
      const distance=Math.max(area.left-X,X-area.right,area.top-Y,Y-area.bottom);
      const fade=(.19+.81*clamp((distance+5)/52))*(.22+.78*clamp(Math.min(Y-top,bottom-Y)/50));
      ctx.globalAlpha=fade*(.77+.23*random(i))*(1-pop);
      const size=r*(1+.27*pop);
      ctx.drawImage(photos[(id*7)%25],X-size,Y-size,2*size,2*size);
      if(pop>0){
        ctx.strokeStyle='#a1faff';ctx.lineWidth=1.2;
        ctx.beginPath();ctx.arc(X,Y,r*(1+.95*pop),0,tau);ctx.stroke();
        for(let j=0;j<10;j++){
          const angle=j*tau/10+i,d=r*(1+pop*(1+random(j)));
          ctx.fillStyle=j%2?'#fac6ff':'#a3f6ff';
          ctx.beginPath();ctx.arc(X+cos(angle)*d,Y+sin(angle)*d,1.6*(1-pop),0,tau);ctx.fill();
        }
      }
    }
    ctx.globalAlpha=1;
  }
  resize();
  window.addEventListener('resize',resize);
  window.addEventListener('scroll',measure,{passive:true});
  atlas.onload=()=>{for(let i=0;i<25;i++)photos.push(portrait(i));measure()};
  atlas.src=window.atlas||'/static/portraits.png';
  return render;
}
