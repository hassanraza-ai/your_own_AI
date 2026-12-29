// Resolve writes on transaction completion so quota errors reach the UI.
let connection;
async function localRecord(method,key,value) {
  if (!connection) connection=new Promise((resolve,reject)=>{
    const request=indexedDB.open("your-own-ai-studio",1);
    request.onupgradeneeded=()=>request.result.createObjectStore("library");
    request.onerror=()=>reject(request.error);
    request.onsuccess=()=>resolve(request.result);
  });
  const db=await connection;
  return new Promise((resolve,reject)=>{
    const tx=db.transaction("library",["get","getAllKeys"].includes(method)?"readonly":"readwrite");
    const store=tx.objectStore("library");
    const request=method==="put" ? store.put(value,key) : method==="getAllKeys" ? store.getAllKeys() : store[method](key);
    tx.oncomplete=()=>resolve(request.result);
    tx.onabort=()=>reject(tx.error || Error("Storage unavailable"));
  });
}
