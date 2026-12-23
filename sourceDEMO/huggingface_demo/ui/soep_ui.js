/* SOEP A1, with the paired full-image and SAHI + FI evaluation. */
(() => {
  for(const key of ['soep','soep_sahi']){
  const label=document.createElement('label');label.className='mode';
  const input=document.createElement('input');input.type='radio';input.name='mode';input.value=key;
  label.append(input,document.createTextNode(methodName(key)));
  document.querySelector('.workspace-tools [value=compare]').closest('label').before(label);
  input.onchange=()=>{
    updateHelp();
    if($('source').value==='video')$('source').onchange();
    else { $('run').disabled=!img; }
  };
  }
})();
