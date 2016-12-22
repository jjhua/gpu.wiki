

 [ CUDA编程接口](http://openhero.blog.51cto.com/434394/96491)

 [GPU 编程入门到精通](http://blog.csdn.net/yu132563/article/details/50234457)

 [菜鸟每天来段CUDA_C -- 多GPU的使用](http://blog.csdn.net/jonny_super/article/details/21539419) 
 
 [CUDA编程接口：多设备系统详细解析](http://blog.sina.com.cn/s/blog_e2c230e20102vsai.html)

 [CUDA学习日志](http://blog.csdn.net/linj_m/article/details/41314763)

多个GPU卡

　Runtime API：cudaGetDeviceCount() 和 cudaGetDeviceProperties() 提供了遍历硬件设备，得到某个设备性能参数的功能。
    
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    int device;
    for (device = 0; device < deviceCount; ++device) {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, device);
    }

    cudaSetDevice() 设置某一块Device作为这个主机host上的某一个运行线程的设备:
    cudaSetDevice(device);
　　这个函数必须要在使用 __global__ 的函数或者Runtime的其他的API调用之前才能生效。 如果没有调用cudaSetDevice()，device 0 就会被设置为默认的设备，接下里的如果还有cudaSetDevice()函数也不会有效果。

