'use strict';
fetch('data.json').then(r => {if (!r.ok) throw new Error('Data unavailable'); return r.json();}).then(data => {
  const el = id => document.getElementById(id), select = el('sample');
  let current, values;
  data.samples.forEach((s,i) => {const option=document.createElement('option');option.value=i;option.textContent=s.id;select.append(option);});
  function path(id, result) {el(id).replaceChildren(...result.steps.map(text => {const li=document.createElement('li');li.textContent=text;return li;}));}
  function renderResult() {
    const result=ConceptTree.classify(data.tree,values);
    el('after-action').textContent=result.action;path('after-path',result);
    const count=values.filter((v,i)=>v!==current.bits[i]).length;
    el('change-status').textContent=count ? `${count} suggested concept change(s). ${result.action===current.action?'The classification is unchanged.':'The classification changed.'} This does not establish that your suggestion is correct.` : 'No suggestions applied. This matches the original tree classification.';
  }
  function show() {
    current=data.samples[Number(select.value)];values=[...current.bits];
    el('photo').src=current.image;el('sample-name').textContent=current.id;
    el('reference').textContent='The image is a saved validation example. Reveal the reference answers below only when you want to compare.';
    el('annotation-details').open=false;
    el('annotations').textContent=`Reference category: ${current.target}. `+data.concepts.map((c,i)=>`${c}: ${current.targets[i]}`).join(' · ');
    el('concepts').replaceChildren();
    data.concepts.forEach((c,i)=>{
      const row=document.createElement('div');row.className='concept';
      const top=document.createElement('div');top.className='concept-top';
      const label=document.createElement('label');label.htmlFor=`concept-${i}`;label.textContent=c.replaceAll('_',' ');
      const input=document.createElement('select');input.id=`concept-${i}`;input.setAttribute('aria-label',`Suggest ${c}`);
      [0,1].forEach(v=>{const option=document.createElement('option');option.value=v;option.textContent=v?'Yes (1)':'No (0)';input.append(option);});
      input.value=values[i];input.addEventListener('change',()=>{values[i]=Number(input.value);renderResult();});top.append(label,input);
      const bar=document.createElement('div');bar.className='probability';const fill=document.createElement('span');fill.style.width=`${100*current.probabilities[i]}%`;bar.append(fill);
      const numbers=document.createElement('div');numbers.className='numbers';numbers.textContent=`Original estimate: ${current.probabilities[i].toFixed(3)} · Original binary value: ${current.bits[i]}`;
      row.append(top,bar,numbers);el('concepts').append(row);
    });
    const before=ConceptTree.classify(data.tree,current.bits);el('before-action').textContent=before.action;path('before-path',before);
    el('request-output').textContent=current.output;
    el('request-explanation').textContent=current.triggers.length ? 'An important concept prediction is uncertain. Please review the concepts and suggest a correction. Triggering concepts: '+current.triggers.join(', ')+'.' : (data.width===0 ? 'Validation selection chose disabled abstention. No human suggestion is requested by this policy.' : 'No monitored probability falls inside the selected uncertainty band. This does not guarantee a correct classification.');
    el('direct').textContent=`Direct ResNet classification: ${current.direct}. It uses the same photograph but has three category outputs instead of five concepts.`;
    renderResult();
  }
  select.addEventListener('change',show);el('reset').addEventListener('click',show);
  el('previous').addEventListener('click',()=>{select.value=(Number(select.value)+data.samples.length-1)%data.samples.length;show();});
  el('next').addEventListener('click',()=>{select.value=(Number(select.value)+1)%data.samples.length;show();});
  show();el('loading').hidden=true;el('workspace').hidden=false;
}).catch(error=>{document.getElementById('loading').textContent='Could not load the local demo: '+error.message+'. Start it with python scripts/build_demo.py --serve.';});
