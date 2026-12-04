const ids=["prior_fraud","p_high_given_fraud","p_high_given_legit","p_location_given_fraud","p_location_given_legit","p_device_given_fraud","p_device_given_legit"];
let model=null;
const $=id=>document.getElementById(id);
const names={F:["F — Fraudulent transaction","Root node. Its prior probability is the baseline fraud rate before observing evidence."],A:["A — Unusually high amount","Evidence node. Its likelihood depends on whether the transaction is fraudulent or legitimate."],L:["L — Unusual location","Evidence node. Its likelihood depends on whether the transaction is fraudulent or legitimate."],D:["D — Unfamiliar device","Evidence node. Its likelihood depends on whether the transaction is fraudulent or legitimate."],R:["R — Flagged for review","Outcome node. Its conditional probability depends on fraud status and all three transaction signals."]};
function num(v){return Number(v)}
function valid(v){return Number.isFinite(v)&&v>=0&&v<=1}
function readModel(){
 const m={prior_fraud:num($("prior").value),flag_cpt:{}};
 ids.slice(1).forEach(id=>m[id]=num($(id).value));
 for(let f=0;f<=1;f++)for(let a=0;a<=1;a++)for(let l=0;l<=1;l++)for(let d=0;d<=1;d++){
  const key=`${f}${a}${l}${d}`;m.flag_cpt[key]=num(document.querySelector(`[data-cpt="${key}"]`).value);
 }
 return m;
}
function fill(m){
 $("prior").value=m.prior_fraud;$("priorRange").value=m.prior_fraud;
 ids.slice(1).forEach(id=>$(id).value=m[id]);
 const body=$("cptTable").querySelector("tbody");body.innerHTML="";
 for(let f=0;f<=1;f++)for(let a=0;a<=1;a++)for(let l=0;l<=1;l++)for(let d=0;d<=1;d++){
  const key=`${f}${a}${l}${d}`,tr=document.createElement("tr");
  tr.innerHTML=`<td>${f}</td><td>${a}</td><td>${l}</td><td>${d}</td><td><input type="number" min="0" max="1" step=".001" data-cpt="${key}" aria-label="Flag probability for ${key}"></td>`;
  tr.querySelector("input").value=m.flag_cpt[key];body.appendChild(tr);
 }
}
function percent(v){return (v*100).toFixed(2)}
function showResults(r){
 [["r1","bar1",r.p_fraud_given_flagged],["r2","bar2",r.p_fraud_given_all_risks],["r3","bar3",r.p_flagged_given_legit_high_device]].forEach(([v,b,x])=>{
  $(v).innerHTML= x===null?"Undefined":`${percent(x)}<small>%</small>`;$(b).style.width=x===null?"0%":`${x*100}%`;
 });
 $("resultStatus").textContent="UPDATED JUST NOW";
}
async function run(){
 const err=$("error");err.hidden=true;
 let m;try{m=readModel()}catch(e){err.textContent="Please complete every model parameter.";err.hidden=false;return}
 for(const id of ids){if(!valid(num($(id).value))){err.textContent=`${id.replaceAll("_"," ")} must be a probability between 0 and 1.`;err.hidden=false;return}}
 for(const [k,v] of Object.entries(m.flag_cpt)){if(!valid(v)){err.textContent=`Flagging probability for state ${k} must be between 0 and 1.`;err.hidden=false;return}}
 const btn=$("runBtn");btn.disabled=true;btn.textContent="Calculating…";
 try{
  const res=await fetch("/api/infer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(m)});
  if(!res.ok){const e=await res.json();throw new Error(e.detail?.[0]?.msg||"Backend rejected the model parameters.")}
  showResults(await res.json());model=m;
 }catch(e){err.textContent=e.message;err.hidden=false}
 finally{btn.disabled=false;btn.innerHTML='Run inference <b>→</b>'}
}
async function init(){
 const m=await (await fetch("/api/defaults")).json();model=m;fill(m);await run();
 $("priorRange").addEventListener("input",e=>$("prior").value=e.target.value);
 $("prior").addEventListener("input",e=>$("priorRange").value=e.target.value);
 $("runBtn").addEventListener("click",run);
 $("resetBtn").addEventListener("click",()=>{fill(m);run()});
 document.querySelectorAll(".node-group").forEach(n=>{
  n.addEventListener("mouseenter",()=>{const x=names[n.dataset.node];$("nodeInfo").innerHTML=`<b>${x[0]}</b><span>${x[1]}</span>`});
  n.addEventListener("click",()=>{const x=names[n.dataset.node];$("nodeInfo").innerHTML=`<b>${x[0]}</b><span>${x[1]}</span>`});
 });
}
init().catch(e=>{ $("error").hidden=false;$("error").textContent="Could not load default model. Ensure the FastAPI server is running."});
