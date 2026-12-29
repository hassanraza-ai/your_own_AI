const prefix="your-own-ai-studio-";
const version=prefix+"v4.0.0-classifier";
const shell=["./","index.html","wiki.html","style.css","icon.svg","manifest.webmanifest",
  "tasks.js","studio.js","monitor.js","app.js","workspace.js","storage.js","settings.js","gallery.js","worker.js","engine.js","vendor/tf.min.js"];
const allowed=new Set(shell.map(path=>new URL(path,self.registration.scope).href));
self.addEventListener("install",event=>{
  event.waitUntil(caches.open(version).then(cache=>cache.addAll(shell.map(path=>new Request(path,{cache:"reload"})))));
});
self.addEventListener("activate",event=>{
  event.waitUntil(caches.keys().then(names=>Promise.all(names.filter(n=>n.startsWith(prefix)&&n!==version)
    .map(n=>caches.delete(n)))).then(()=>self.clients.claim()));
});
self.addEventListener("fetch",event=>{
  if (event.request.method!=="GET" || !allowed.has(event.request.url)) return;
  event.respondWith(caches.open(version).then(async cache=>(await cache.match(event.request)) || fetch(event.request)));
});
