/* BoT-SORT is always enabled for video; no optional tracking switch. */
(() => {
  window.isVideoTrackingEnabled=()=>true;
  const note=document.createElement('p');note.className='tracking-stride-note';
  note.textContent='BoT-SORT \u006cu\u00f4n b\u1eadt, kh\u00f4ng d\u00f9ng ReID. Ch\u1ec9 t\u00ednh ID c\u00f3 \u00edt nh\u1ea5t 3 frame quan s\u00e1t. N m\u1eb7c \u0111\u1ecbnh l\u00e0 5; s\u1ed1 \u0111\u1ed1i t\u01b0\u1ee3ng theo ID l\u00e0 \u01b0\u1edbc l\u01b0\u1ee3ng.';
  document.querySelector('.settings-video').append(note);
})();
