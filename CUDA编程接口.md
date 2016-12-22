　Runtime API：cudaGetDeviceCount() 和 cudaGetDeviceProperties() 提供了遍历硬件设备，得到某个设备性能参数的功能。

 [ CUDA编程接口](http://openhero.blog.51cto.com/434394/96491)

多个GPU卡
int deviceCount;
　　cudaGetDeviceCount(&deviceCount);
　　int device;
　　for (device = 0; device < deviceCount; ++device) {
　　cudaDeviceProp deviceProp;
　　cudaGetDeviceProperties(&deviceProp, device);
　　}
　　cudaSetDevice() 设置某一块Device作为这个主机host上的某一个运行线程的设备:

　　cudaSetDevice(device);

　　这个函数必须要在使用 __global__ 的函数或者Runtime

　　的其他的API调用之前才能生效。 如果没有调用cudaSetDevice()，device 0 就会被设置为默认的设备，接下里的如果还有cudaSetDevice()函数也不会有效果。
