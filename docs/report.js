const graph=document.querySelector('#graph'),slider=document.querySelector('#slider'),out=document.querySelector('#step');
const labels=[...document.querySelectorAll('#numbers strong')];
let index=20;
function render(){
 const w=graph.clientWidth,h=graph.clientHeight;
 if(!w||!h)return;
 const left=23,right=w-25,top=13,bottom=h-32;
 const x=i=>left+i*(right-left)/20, y=v=>bottom-v*(bottom-top)/6;
 let content='';
 for(let a=0;a<=6;a++){
  content+='<line x1="'+left+'" x2="'+right+'" y1="'+y(a)+'" y2="'+y(a)+'" stroke="#dce5f1"/><text x="1" y="'+(y(a)+4)+'">'+a+'</text>';
 }
 for(let i=0;i<=20;i+=(w<390?10:5))content+='<text x="'+x(i)+'" y="'+(h-6)+'" text-anchor="middle">'+(i*100).toLocaleString('en-US')+'</text>';
 content+='<line x1="'+x(index)+'" x2="'+x(index)+'" y1="'+top+'" y2="'+bottom+'" stroke="#6e869d" stroke-dasharray="4 4"/>';
 losses.forEach((s,j)=>{
  const color=getComputedStyle(labels[j]).color;
  content+='<path d="M'+s.map((a,i)=>x(i)+' '+y(a)).join(' L')+'" stroke="'+color+'" stroke-width="2.8" fill="none"/>';
  content+='<circle cx="'+x(index)+'" cy="'+y(s[index])+'" r="4.4" fill="'+color+'" stroke="white" stroke-width="1.6"/>';
  labels[j].textContent=s[index].toFixed(4);
 });
 graph.innerHTML='<svg width="100%" height="100%" viewBox="0 0 '+w+' '+h+'" aria-hidden="true">'+content+'</svg>';
 out.textContent=(index*100).toLocaleString('en-US');
 slider.setAttribute('aria-valuetext','第 '+(index*100)+' 步');
}
slider.oninput=()=>{index=Number(slider.value)/100;render()};
graph.addEventListener('click',ev=>{
 const rect=graph.getBoundingClientRect();
 index=Math.min(20,Math.max(0,Math.round(20*(ev.clientX-rect.left-23)/(rect.width-48))));
 slider.value=index*100;render();
});
render();window.addEventListener('resize',render);
