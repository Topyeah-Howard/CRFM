import os,sys,ctypes as C,errno,socket
s=C.CDLL('libseccomp.so.2')
s.seccomp_init.restype=C.c_void_p
ctx=C.c_void_p(s.seccomp_init(0x7fff0000))
for name in (b'socket',b'connect',b'bind',b'listen',b'accept',b'accept4',b'sendto',b'sendmsg',b'sendmmsg'):
 nr=s.seccomp_syscall_resolve_name(name)
 if nr<0 or s.seccomp_rule_add(ctx,0x50000|errno.EPERM,nr,0):raise RuntimeError(name)
if s.seccomp_load(ctx)!=0:raise RuntimeError('filter')
try:
 socket.socket()
 raise RuntimeError('socket available')
except PermissionError:print('Socket creation blocked',flush=True)
os.execvp(sys.argv[1],sys.argv[1:])
