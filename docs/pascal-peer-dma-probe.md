# Phase 0 Root 操作单:安装 VRAMShare 补丁版 nvidia_drm(跨卡 dma-buf 探针的前置)

状态:操作单(分支 `pascal`),服务 Phase 0 探针 `tests/gpu/peer-dma-probe.sh`(由并行工作落地)。
方法与拒绝原则同 [AGENTS.md](../AGENTS.md):**宁可拒绝,不可猜**;每一步标注是否需要 root、
验证什么、失败意味着什么;任何一步失败按第 5 节解读,不跳步、不临场发明步骤。
机器事实一节为 2026-12-05 在本机逐条核实的结果;补丁可应用性做过 `patch --dry-run` 核验。

步骤的依据是 VRAMShare(Cinderella-Man/vramshare)自己的文档,每步注明出处:
[guide.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/guide.md)(总流程)、
[volta-dmabuf.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/volta-dmabuf.md)(驱动 580 / Pascal 的逐节细节,V2/V3/V4)、
[dmabuf-drivers.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/dmabuf-drivers.md)(非文档钦定驱动版本的 diff 构建法)、
[how-it-works.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/how-it-works.md)(原理与 stock 行为)、
`scripts/drv-test.sh` 与 `scripts/boot/peer-vidmem-dmabuf-580.diff`(其脚本与预置 diff)。

## 1. 目的与原理

VRAMShare 是 NVIDIA 驱动中 `nvidia-drm` 模块的一个**可选选项**:模块参数
`peer_vidmem_dmabuf`(布尔,默认关)。开启后,一张卡上的 Vulkan 可以把自己的显存导出为
dma-buf,另一张卡的内核驱动可以把这个 dma-buf 映射过来、用自己的 DMA 引擎经 PCIe 直读直写
——数据不经过系统内存(how-it-works.md "What this is, and what it is not";导出侧给每个
导入设备一个无页、单条目的 SGT,DMA 地址是该缓冲在导出卡 BAR1 窗口里的映射,导入侧走
`nvidia.ko` 本来就支持的 `nv_register_sgt` 路径)。

它**不是 CUDA P2P**:`nvidia-smi topo -p2p r` 仍报 `NS`,`cudaDeviceCanAccessPeer` 仍为 0;
CUDA 看不见这块共享内存(how-it-works.md)。1070(sm_61)与 3060(sm_86)代际不同,CUDA
拒绝这对卡的对等访问,这正是 vf 层跨卡拷贝(Phase 0 探针)需要绕的墙:探针用 Vulkan +
dma-buf 验证"一张卡的内核驱动能映射另一张卡的显存并逐字正确地搬数"这一机制,为 vf 后续
把跨卡拷贝接进层提供机制前提(vf 集成是 Phase 1,不在本单)。

诚实的改动范围(README.md "What it takes"、how-it-works.md):**只换 `nvidia_drm.ko` 一个
模块,且以 insmod 装进内存——磁盘上的 stock 模块、`nvidia.ko`、`libcuda`、驱动用户态全部
原封不动**。选项关闭时模块行为与 stock 完全一致(how-it-works.md:"With the option off,
the module behaves exactly like the stock one (checked: same refusal, same log line)")。
重启即回到 stock(本机则回到"根本不加载"的现状,见第 2 节与第 6 节)。

## 2. 现状核对表(2026-12-05 核实)

| 检查项 | 检查命令 | 本机现状 | 意义 / 偏差 |
|---|---|---|---|
| 内核与头文件 | `uname -r; ls -ld /lib/modules/$(uname -r)/build` | `6.12.118+deb13-amd64`;build 软链在 | 构建需要内核头;有 |
| 编译器 | `gcc --version \| head -1` | gcc 14.2.0(Debian 14.2.0-19) | 与运行驱动同编译器(`/proc/driver/nvidia/version` 同报 14.2.0) |
| 驱动 | `cat /proc/driver/nvidia/version` | `580.196.11`,闭源(无 "Open Kernel Module" 字样) | volta-dmabuf.md 的适用前提(Pascal 卡须闭源 580);版本与其文档测过的 580.178.04 不同,见第 7 节 |
| DKMS 源树 | `ls /usr/src/nvidia-580.196.11/` | 五个模块目录 + `Makefile`/`Kbuild`/`dkms.conf`,`nvidia-drm/` 源码齐 | 构建从这棵树副本开始 |
| 发行版补丁 | `grep -E '^PATCH(_MATCH)?\[' /usr/src/nvidia-580.196.11/dkms.conf` | **无输出**(也无 `patches/` 目录) | dmabuf-drivers.md 的"先打 dkms.conf 所列补丁"在本机为空操作,命令仍要跑(确认其为空) |
| stock 模块文件 | `ls -l /lib/modules/$(uname -r)/updates/dkms/nvidia-drm.ko` | 5,311,888 B,2026-11-28 20:53;`dpkg -S` 无归属;`/var/lib/dkms/nvidia/580.196.11/` 与 `/var/log/nvidia-installer.log` 在 | **备份对象的真实路径**;驱动经 NVIDIA `.run` 安装(DKMS 方式),不是 Debian 包 |
| GPU | `nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv,noheader` | `0, GTX 1070, 00000000:05:00.0, 8192 MiB`;`1, RTX 3060, 00000000:0B:00.0, 12288 MiB` | 探针的两张卡 |
| 拓扑 | `nvidia-smi topo -m` | GPU0–GPU1 `PHB`,CPU 亲和 0-31 | 两卡都在 CPU 根端口——VRAMShare 的前提(同一芯片组后不工作,README) |
| BAR1 | guide.md 步骤 4 的 `sudo lspci -vv` 命令(见下) | 两卡均 256 MiB | **上限**:Pascal 的 256M 窗口是固定的(guide.md 步骤 4 原文:"shares buffers of up to about 200 MB");ReBAR 扩窗不在本单范围 |
| nvidia_drm 状态 | `lsmod \| grep nvidia_drm; ls /dev/dri` | **未加载**;`/dev/dri` 不存在;已加载的是 `nvidia`/`nvidia_modeset`/`nvidia_uvm` | 换模块时无人在用;`rmmod` 步骤预期失败(见 3.8) |
| 不加载的原因 | `grep nvidia /etc/modprobe.d/nvidia-custom.conf` | `options nvidia-drm modeset=0` + `blacklist nvidia_drm` | 只约束 modprobe/udev 自动加载;`insmod` 不读 modprobe.d,不受影响;重启后仍是"不加载"现状 |
| 桌面 | `systemctl is-active display-manager` | **active**(本机 DM 于 2026-12-06 由 lightdm 换为 gdm3;本单一律经 `display-manager` 别名操作,不依赖具体 DM;GNOME 会话由其拉起,Xorg/gnome-shell 于 vt2) | 3.8 会终止桌面会话,屏幕回到文字控制台——**闪断,未保存工作先存**;2026-12-06 起本机 DM 为 gdm3(此前 lightdm);vf-xgpu 的 systemd unit 用 `Before=display-manager.service` 别名排序,DM 换用不受影响 |
| IOMMU | `cat /proc/cmdline; ls /sys/kernel/iommu_groups/ \| wc -l` | 命令行**无 `iommu=pt`**;VT-d 已开(48 个组,非直通) | 与其文档前提的偏差:guide.md 步骤 3 "Every VRAMShare test ran with it"。条件步骤 3.7 处理 |
| Secure Boot | `ls -d /sys/firmware/efi 2>/dev/null \|\| echo legacy` | legacy BIOS(`/sys/firmware/efi` 不存在) | 无签名强制,`insmod` 自建模块可行(guide.md 步骤 2 要求关 Secure Boot——此处不适用) |
| Vulkan loader | `dpkg -l libvulkan1` | `1.4.309.0-1` 已装 | 探针的运行前置;无需 apt |
| Vulkan ICD / 头文件 | `ls /usr/share/vulkan/icd.d/; ls /usr/include/vulkan/vulkan.h` | 只有 Mesa ICD(无 `nvidia_icd.json`);`vulkan.h` 在 | 探针包装自带临时 ICD json,不需要 root 动作;NVIDIA 的 ICD 库 `libGLX_nvidia.so.0` 在 |
| CUDA 工具链 | `ls /home/ecjon/code/pascal-forever/toolkits/cuda-12.9.2/bin/nvcc` | 在 | 探针构建参照所用 |
| kmod 工具位置 | `ls /usr/sbin/modinfo /usr/sbin/dkms` | 在 `/usr/sbin` | 普通用户 PATH 可能不含 `/usr/sbin`,非 root 步骤前先 `export PATH="$PATH:/usr/sbin"`(root 经 sudo 自带) |
| 补丁可应用性 | `cd /usr/src/nvidia-580.196.11 && patch -p2 --dry-run < <(curl -sL https://raw.githubusercontent.com/Cinderella-Man/vramshare/main/scripts/boot/peer-vidmem-dmabuf-580.diff)` | **2026-12-05 干跑通过**(三文件全检,rc=0);源码 `grep -c peer_vidmem` 为 0(确为 stock) | 预置 diff 与本机 580.196.11 源码上下文吻合 |

BAR1 行所引命令(guide.md 步骤 4 原文):

```bash
for d in $(lspci -D -d 10de::0300 | awk '{print $1}') $(lspci -D -d 10de::0302 | awk '{print $1}'); do echo "$d $(sudo lspci -vv -s $d | grep -oE 'Region 1:.*|BAR 1: current size.*' | tr '\n' ' ')"; done
```

## 3. Root 步骤

顺序执行。标注(root)的步骤需要 root 密码;(非 root)的步骤普通用户即可。
每步给出:验证什么(通过判据)、失败意味着什么。

### 3.1 克隆 VRAMShare 仓库(非 root)

出处:guide.md 步骤 1。

```bash
git clone https://github.com/Cinderella-Man/vramshare.git ~/vramshare
ls ~/vramshare/scripts/boot/peer-vidmem-dmabuf-580.diff
```

- **验证**:预置 580 diff 文件存在(它就是其开机安装 `vramshare-boot` 实际使用的同一份
  补丁,文件头自述 "Apply with patch -p2 in /usr/src/nvidia-<version>";分支
  `580-peer-vidmem-dmabuf`,commit `9904ca0`,how-it-works.md "The change")。
- **失败意味着**:网络问题或仓库结构变化;不要手工写补丁,先解决网络再重试。

### 3.2 备份 stock 模块(root)

出处:本单自设(volta-dmabuf.md V3 的回滚是"重启回 stock";备份是额外保险,使不重启也能
恢复、且防误覆盖——正常流程不写任何磁盘文件)。

```bash
sudo install -D -m 0644 "/lib/modules/$(uname -r)/updates/dkms/nvidia-drm.ko" \
  "$HOME/nvidia-drm.ko.stock-580.196.11-$(uname -r)"
sha256sum "/lib/modules/$(uname -r)/updates/dkms/nvidia-drm.ko" \
  "$HOME/nvidia-drm.ko.stock-580.196.11-$(uname -r)"
```

- **验证**:两行 SHA-256 完全一致;备份落在 `$HOME/nvidia-drm.ko.stock-580.196.11-6.12.118+deb13-amd64`。
- **失败意味着**:路径不对(先重跑第 2 节 stock 模块行确认真实路径);找不到文件说明模块
  布局与核实结果不符——停下核对,不要继续。

### 3.3 取 VRAMShare 的 580 diff(非 root)

出处:dmabuf-drivers.md("Building for another driver version",580 用 `tools/open-gpu-kernel-modules-580`)与 `scripts/boot/peer-vidmem-dmabuf-580.diff`。主路用预置 diff(零下载量、
内容与子模块生成的相同);备路用其文档命令从子模块重新生成:

```bash
# 主路:仓库预置 diff(3.1 已确认存在)
DIFF="$HOME/vramshare/scripts/boot/peer-vidmem-dmabuf-580.diff"

# 备路(仅当预置 diff 干跑失败时):从子模块按其文档生成
# cd ~/vramshare
# git submodule update --init --depth 1 tools/open-gpu-kernel-modules-580
# git -C tools/open-gpu-kernel-modules-580 fetch -q --deepen=1   # 取父 commit(NVIDIA 自家 580 发布点)
# git -C tools/open-gpu-kernel-modules-580 diff HEAD~1 HEAD -- kernel-open/nvidia-drm > ~/peer-vidmem.diff
# DIFF="$HOME/peer-vidmem.diff"
```

- **验证**:`DIFF` 指向的文件存在且非空;`head -1 "$DIFF"` 应见其自述头(580/590,
  commit `9904ca0`,`patch -p2`)。
- **失败意味着**:预置 diff 缺失或头不符 → 用备路从子模块生成(dmabuf-drivers.md 原文,
  615→580 替换);两路都失败 → 停,不动机器。

### 3.4 复制驱动源码副本(非 root)

出处:volta-dmabuf.md V2 / dmabuf-drivers.md(`V=$(modinfo -F version nvidia)` 的版本探测
是文档原文;本机版本是 580.196.11,与文档例中的 580.178.04 不同,探测命令天然适配)。

```bash
export PATH="$PATH:/usr/sbin"        # 本机 modinfo 在 /usr/sbin(root 经 sudo 自带)
V=$(modinfo -F version nvidia)       # 期望输出:580.196.11
cp -a "/usr/src/nvidia-$V" "$HOME/nv580-src"
ls "$HOME/nv580-src/nvidia-drm/nvidia-drm-gem-nvkms-memory.c"
```

- **验证**:`$V` 为 `580.196.11`;副本里三个将被改的文件(`nvidia-drm-gem.c`、
  `nvidia-drm-gem-nvkms-memory.c`、`nvidia-drm-gem-nvkms-memory.h`)都在。
- **失败意味着**:`modinfo` 报错 → PATH 问题(用 `/usr/sbin/modinfo`);副本缺文件 →
  DKMS 树布局与核实不符,停下核对。

### 3.5 应用补丁(非 root)

出处:dmabuf-drivers.md("Before `patch`, apply the files in `patches/` that `dkms.conf`
lists for your kernel… then `patch -p2`");先干跑是本单的安全增强(拒绝原则),正式应用
命令与文档一致。

```bash
cd "$HOME/nv580-src"
grep -E '^PATCH(_MATCH)?\[' dkms.conf        # 本机:无输出(空操作,确认即可)
patch -p2 --dry-run < "$DIFF"                # 干跑:只检不改
patch -p2 < "$DIFF"
grep -c peer_vidmem nvidia-drm/*.c nvidia-drm/*.h   # 正对照:应为非零
```

- **验证**:干跑 rc=0、无 `.rej`;正式应用后 `grep -c` 在三个文件里合计非零(选项代码已进)。
- **失败意味着**:干跑失败 = 580.196.11 的 `nvidia-drm` 源码与预置 diff 上下文漂移 →
  改用 3.3 的备路(子模块生成的 diff,上下文窗口更小);备路也失败 → 停,把失败输出记入
  报告(2026-12-05 干跑是通过的,若今日失败说明源码树被改过,先查 `/usr/src` 的改动时间)。

### 3.6 构建(非 root;需要内核头)

出处:volta-dmabuf.md V2 / guide.md 步骤 6(命令原文;只构建,不安装——"Only
`nvidia-drm.ko` is used. Nothing is installed yet")。

```bash
make -C "$HOME/nv580-src" -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm "$HOME/nv580-src/nvidia-drm.ko" | grep peer
modinfo -F vermagic "$HOME/nv580-src/nvidia-drm.ko"    # 应含 6.12.118+deb13-amd64
```

- **验证**:V2 原文的期望行——
  `peer_vidmem_dmabuf:Export video memory as dma-bufs another GPU can import (P2P through BAR1) (bool)`;
  vermagic 与运行内核一致。文档称约 30 秒,本机整树(含 157 MB 的 `nvidia.ko`,-j32)按
  DKMS 例行构建估几分钟,只以 vermagic 与 peer 参数行为准,不以时长为准。
- **失败意味着**:缺内核头 → 装 `linux-headers-amd64`(本机已核实在,不应发生);
  `nvidia-drm` 编译错误 → 若 3.5 用的是整文件覆盖路线(guide.md/V2 的三文件拷法,为其
  580.178.04 钦定流程),那是 580.196.11 源码漂移的典型症状,改走 diff 路线;其他错误原样
  记录,不猜。

### 3.7 (条件,root + 重启)IOMMU 直通——与其文档前提对齐

出处:guide.md 步骤 3(Intel 行原文;本机 CPU 为 GenuineIntel)。
本机现状:VT-d 已开但**无 `iommu=pt`**(第 2 节)。其文档明言每次测试都跑在此配置下;
本单不把它设为硬门槛,但**探针失败时的第一复测前提就是补这步**(第 5 节)。注意:此步
重启——insmod 装的模块会随重启消失,所以必须在 3.8 之前做,或探针失败后回头补做再重走 3.8。

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 intel_iommu=on iommu=pt"/' /etc/default/grub
sudo update-grub && sudo reboot
cat /proc/cmdline    # 期望:包含 iommu=pt
```

- **验证**:`/proc/cmdline` 含 `iommu=pt`;重启后 `nvidia-smi` 仍健康。
- **失败意味着**:重启后驱动不健康 → 与本步无关的既有问题,按第 6 节回到现状再诊;
  不做此步而直接探针,结果照记,但结论须注明"未在 iommu=pt 下"(诚实边界,第 7 节)。

### 3.8 桌面会话处理与模块更换(root;**桌面闪断**)

出处:volta-dmabuf.md V3(命令原文)+ `scripts/drv-test.sh`(它额外停
`nvidia-persistenced`)。V3 原文:"The desktop holds `nvidia-drm`, so it has to stop";
本机 nvidia_drm 本就未加载(第 2 节),停桌面是同一文档序列的安全做法——且 `modeset=1
fbdev=1` 的换入会新建 DRM/fbdev 节点,文档化顺序先停后换最稳。

**先存好一切未保存工作。** 执行后 gnome-shell 会话终止,屏幕落在文字控制台(可 SSH 则更稳)。
第一行让内核崩溃后自动重启而不是挂死(V3 原文,仅本次开机有效)。

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager          # Debian 上经 display-manager 别名;本机当前为 gdm3(2026-12-06 前为 lightdm),桌面会话至此终止
sudo systemctl stop nvidia-persistenced 2>/dev/null; sleep 3   # drv-test.sh 同款;本机当前 inactive
sudo rmmod nvidia_drm                        # 本机预期失败:"not currently loaded"——这不是错误,继续
sudo modprobe drm_kms_helper   # in-tree 依赖;insmod 不解析依赖,本机 blacklist 使其从未被拉入(2026-12-05 实测补)
lsmod | grep drm_kms_helper    # 期望:在
sudo insmod "$HOME/nv580-src/nvidia-drm.ko" modeset=1 fbdev=1 peer_vidmem_dmabuf=1
sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf   # 期望:Y
```

要点(依其 diff 源码 `module_param_named(peer_vidmem_dmabuf, …, bool, 0400)` 与 V3):

- **模块参数名是 `peer_vidmem_dmabuf`**,布尔,默认关,加载时以命令行参数传入(insmod 不读
  `/etc/modprobe.d`,故 `nvidia-custom.conf` 的 `modeset=0` 与 `blacklist` 不影响本次装载)。
- **`modeset=1` 必须带**:不带时 nvidia_drm 不建 DRM 设备,探针无从谈起(参数文件
  `/sys/module/nvidia_drm/parameters/modeset` 应读作 `Y`)。
- 参数文件权限位 0400——**只有 root 可读**,验证用 `sudo cat`(普通用户的探针以该参数文件
  的**存在**为判据——stock 模块没有这个参数,存在即补丁模块在;内容不可读(0400)不构成
  拒绝;是否开启(`Y`)由 3.8 的 root 验证确认)。
- **不要**套用 `drv-test.sh` 的 `rmmod nvidia_drm && insmod …` 链式写法:本机模块未加载,
  `rmmod` 失败会把整条链短路、跳过 `insmod`。本单用 V3 的分步原文正是为此。
- **依赖前置是本机实测补充,非 VRAMShare 文档步骤**(其 V3 流程假设 stock 的 modprobe 路径,
  依赖自动进来;本机 nvidia_drm 从未加载,`drm_kms_helper` 缺席,15 行 Unknown symbol 全为其
  导出符号——2026-12-05 dmesg + `modules.symbols` 逐条核对)。`drm_kms_helper` 是纯符号导出的
  内核自带模块,加载不绑定设备。

- **验证**:参数文件读出 `Y`。
- **失败意味着**:`insmod` 报 `Operation not permitted` → 签名强制(本机 legacy BIOS,不应
  发生;若发生即第 5 节查 Secure Boot 行);报 `Invalid module format` → vermagic 与内核
  不符,回到 3.6;报 `Unknown symbol` → 所对驱动与运行中的 `nvidia.ko` 版本不配,确认构建
  源自 `/usr/src/nvidia-580.196.11`;版本吻合仍报 Unknown symbol → 缺 in-tree 依赖
  (2026-12-05 实测即此):`modprobe` 补齐依赖模块后按原文重试,见第 5 节;参数读出 `N`
  或无此文件 → insmod 参数名打错,rmmod 后按原文重装。

### 3.9 装后验证与桌面恢复(root 装载,验证混合)

出处:V3 的参数检查 + guide.md 步骤 7 的期望(节点出现、驱动健康)+ `systemctl start
display-manager` 为停桌面的对称恢复操作(V3 只停不启——其测试机无桌面可回;起不来就重启,
见第 6 节)。

```bash
sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf   # Y(0400,须 root)
sudo systemctl start display-manager                            # display-manager(X)回来;桌面会话是新的
ls -l /dev/dri/                                                 # 期望:card0 card1 renderD128 renderD129
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader   # 两卡,580.196.11,无报错
systemctl is-active display-manager                             # active
```

- **验证**:参数 `Y`;`/dev/dri` 两卡四节点齐全(此前不存在);`nvidia-smi` 正常列出两张卡;
  登录后桌面可用。
- **失败意味着**:`/dev/dri` 缺 → `modeset` 未生效,rmmod 后带 `modeset=1` 重装;
  `nvidia-smi` 失败 → 模块与运行驱动不配,按第 6 节回滚;display-manager 起不来 →
  `journalctl -u display-manager -b` 看一行,然后**重启**(重启即回 stock、回到今日原状,损失为零)。

## 4. 装好后:构建并运行探针(非 root)

前提:3.9 全过。探针脚本 `tests/gpu/peer-dma-probe.sh` 由并行工作落地;它对 `toolkits/
cuda-12.9.2` 构建、生成自己的临时 Vulkan ICD json(第 2 节已核实 loader `libvulkan1`
1.4.309.0 与 `vulkan.h` 都在,**不需要任何 root 动作**,也不需要 `nvidia_icd.json`:

```bash
cd /home/ecjon/code/pascal-forever
bash tests/gpu/peer-dma-probe.sh
```

- **PASS 长什么样**(语义以其脚本自身输出为准,这里按其机制与 VRAMShare V4 的判据描述):
  两个方向各完成一次跨卡拷贝并**逐字校验**(对端读回全对,`0 wrong words` 语义),导出方
  报告为 `nvidia_drm`(而不是普通 `drm`——那意味着 stock 模块在用,guide.md 步骤 8 原文),
  并给出吞吐与 4 字节延迟一类数字;进程退出码 0。
- **数字落在哪里**:以探针的标准输出/其写出的日志为准;**一切测量以探针输出为准,不以
  假设为准**(AGENTS.md 第 8 条)。本机两卡均为 PCIe 256 MiB BAR1,Pascal 窗口固定,
  可共享缓冲上限约 200 MB(guide.md 步骤 4)——探针的缓冲尺寸应在此内。
- **exit 2**:模块不在(未换、已被重启清掉、或装的是 stock)时探针以退出码 2 拒绝,这是
  **预期行为**,不是探针故障——重走 3.8。参数文件**存在但仅 root 可读(0400)不触发
  exit 2**:判据是文件的存在,exit 2 只意味着它不存在(模块未加载/被重启清掉/是 stock)。
- **权限**:本机用户已在 `video` 组;2026-12-05 实测:Debian 新建的 renderD 节点为
  `0660 root:render`(ACL 仅放行 DM 用户;当时为 lightdm),`video` 组**不能**打开它,`render` 组成员是
  必需的。若探针报 `/dev/dri/renderD*` 打不开(EACCES),按其 guide.md 步骤 9 的原文补救:
  `sudo usermod -aG render $USER`;补救后**新开一次登录**(或在 root 会话里
  `su - $USER` 起一个登录 shell)即读到新组,无需注销桌面。
- **对照验证(可选,root)**:VRAMShare 自家的 V4 工具(`tools/p2p_dmabuf.cpp`,guide.md
  步骤 8 原文)可交叉印证——`sudo apt install -y libvulkan-dev` 后于 `~/vramshare/tools`
  编译运行 `./p2p_dmabuf 0 1 64` / `./p2p_dmabuf 1 0 64`,期望各行以 `ALL OK` 结尾、
  `dma-buf in the kernel` 行报 `nvidia_drm`。它跑通而探针跑不通,差异在探针;反之亦然。
  2026-12-05 本机非 root(render 组,自带 `api_version":"1.2.0"` 的 ICD json)实测:**两方向
  均 `ALL OK`、rc=0**——1070 导出:B 写入 A 校验 OK(6.77 GB/s)、B 读 A 校验 OK(2.62 GB/s);
  3060 导出:5.96 / 2.56 GB/s;`A fills its exported buffer` 225 / 752 GB/s(显存无疑)。
  `bufinfo` 行因 debugfs 仅 root 可读而跳过(信息性行,不判成败)。注意该工具**从不**把
  dma-buf 导回导出卡:导出侧 A 一律用自己的原生 Vulkan buffer 填充与校验——探针的同构改法
  以此为据(第 5 节)。

## 5. 每一步失败的解读

| 症状 | 最可能的原因 | 处置 |
|---|---|---|
| `git clone` 失败 | 网络 | 解决网络重试;仓库结构变了就停下核对,不手写补丁 |
| 3.2 找不到 stock .ko | 模块布局与核实不符 | 重跑第 2 节该行确认真实路径;不要备份错文件 |
| 3.5 干跑失败(hunk failed) | 580.196.11 源码与预置 diff 漂移 | 改用 3.3 备路(子模块按 `9904ca0` 父提交生成 diff);再失败 → 停,记录输出 |
| 3.5 应用成功但 `grep -c` 为 0 | patch 静默跳过 / 打错目录 | 确认在 `$HOME/nv580-src` 内、`-p2` 正确;重跑干跑看逐文件输出 |
| 3.6 make 报内核头缺失 | 未装 headers | 本机已核实有;若报错,`ls -ld /lib/modules/$(uname -r)/build` 复核后再论 |
| 3.6 make 在 nvidia-drm 报类型错 | 用了 V2 的三文件整覆盖(guide.md 钦定的 580.178.04 流程)而本机源码已漂移 | 改走 diff 路线(3.3/3.5);不逐条手改源码 |
| 3.6 make 报 `stdarg.h: 没有那个文件或目录`(conftest 大批 undef) | `/lib/modules/…/build` 是符号链接,make 以单一 SYSSRC 路径驱动 conftest 走"单一树"分支,include 探测全空 | `SYSSRC` 与 `SYSOUT` 分离重跑:`SYSSRC=/usr/src/linux-headers-$(uname -r)-common SYSOUT=/usr/src/linux-headers-$(uname -r)-amd64`,先 `rm -rf ~/nv580-src/conftest`(2026-12-05 由此修好,make_rc=0) |
| 3.6 modinfo 无 peer 行 | 补丁未落 / 看错文件 | 确认路径 `$HOME/nv580-src/nvidia-drm.ko` 与 3.5 的正对照 |
| 3.8 insmod `Operation not permitted` | 签名强制(Secure Boot) | 本机 legacy BIOS 不适用;若发生,核对 `ls -d /sys/firmware/efi`,如实记录 |
| 3.8 insmod `Invalid module format` | vermagic 与运行内核不符 | 回 3.6,确认 `SYSSRC` 指向运行内核的 build |
| 3.8 insmod `Unknown symbol …` | 模块与运行中的 `nvidia.ko`/`nvidia_modeset.ko` 版本不配 | 先核实版本与 vermagic;吻合则缺 in-tree 依赖(2026-12-05 实测):按 `nm -u nvidia-drm.ko` 对照 `modules.symbols` 找齐导出模块,逐个 `modprobe` 后按原文重试一次;再失败 → 停,记录输出 |
| 3.8 参数读出 `N` / 无此文件 | insmod 漏了 `peer_vidmem_dmabuf=1` 或参数名打错 | `sudo rmmod nvidia_drm` 后按 3.8 原文重装 |
| 3.9 无 `/dev/dri` | `modeset=1` 未生效 | 同上重装;`nvidia-custom.conf` 的 `modeset=0` 只管 modprobe,不影响 insmod |
| 3.9 `nvidia-smi` 失败 | 换入模块与驱动其余部分不配 | 第 6 节回滚(重启即可),如实记录 |
| display-manager 起不来 | 会话恢复问题 | `journalctl -u display-manager -b`(本机 DM 当前为 gdm3,2026-12-06 前为 lightdm)取一行;重启(回 stock,无损) |
| 探针 exit 2 | 模块不在/是 stock | 预期拒绝;重走 3.8–3.9 |
| 探针报 VkResult -9(VK_ERROR_INCOMPATIBLE_DRIVER) | 脚本生成的最小 ICD json 缺 `api_version`,loader(1.4.309)把整个 json 跳过("does not have an 'api_version' field. Skipping ICD JSON"),`vkCreateInstance: Found no drivers!`(2026-12-05 `VK_LOADER_DEBUG=all` 实测) | 生成的 json 在 `ICD` 对象内带上 `"api_version":"1.2.0"`(探针所请求的实例版本) |
| 探针报 `no common memory type` / 导出方是 `drm` | stock 模块在用或选项未开(guide.md 步骤 8 原文) | 确认 3.8 参数为 `Y`;重启会清掉手工换入的模块,须重装 |
| 探针逐字校验错(wrong words) | 主板在该两槽间不搬运对等流量(volta-dmabuf.md Limits) | 本机两卡均在 CPU 根端口,此因概率低;先补 3.7 的 `iommu=pt` 重启后复测,仍错则如实记录——**不调参掩盖** |
| 探针跑通但数字可疑 | 未按"单向进行"跑 / BAR1 上限 | 见第 7 节:满双工 BAR1 流量其 diff 自述有死锁警告;缓冲 >~200 MB 不可共享 |
| 两个方向都失败,探针却打出 `PASS every check passed` 且 exit 0(**假 PASS,已修**) | `pdp_run_direction` 失败只打 step 行不计数,而 `pdp_exit_code` 只看失败计数;2026-12-05 前的版本两个方向都在同一处失败后仍报全过 | 2026-12-05 修:方向失败计入失败数并打出 `FAIL A->B: the direction did not complete (see the step lines above)`,exit 1。修复后的 5 次失败复跑(run5–14 日志)全部以 exit 1 + 显式 FAIL 行收场,最终通过版 exit 0 |
| `import on <导出卡总线>: NVIDIA_GEM_EXPORT_DMABUF_MEMORY: FAILED: Invalid argument`(两方向都在导出卡自导入处) | **导出卡把 dma-buf 再导入自己**被补丁版模块拒绝(EINVAL);VRAMShare 自家从不这么做——其工具导出侧 A 用自己的原生 Vulkan buffer 填充与校验("A fills its exported buffer"/"checked on A",volta-dmabuf.md V4 期望输出),NCCL fork 的 pair check 也是接收卡"拷自己的显存出来逐字比对"(nccl-reference.md How it works) | 探针已改为**不做自导入**:导出侧原生 Vulkan 填充 + 原生回读,跨卡读/写走导入方的 CUDA alias(2026-12-05 按对照验证重设计;对照工具两方向 `ALL OK`);2026-12-05 晚实测:0x09 NVKMS 包裹绕过(E1),见第 9 节 |
| 每个 `cuMemAlloc`/`cuMemcpyDtoH`/`cuMemsetD32` 都报 `CUDA_ERROR_INVALID_CONTEXT (201)`,而 `cuImportExternalMemory`、kernel launch、stream/event 全正常 | 探针曾 `dlsym("cuMemAlloc")` 拿到**旧版 v1 入口**;`cuda.h` 把这些名字 `#define` 成 `_v2`,v1 入口在 primary context 上直接拒绝(2026-12-05 最小复现定位:同进程内链接 `-lcuda`(即 `_v2`)一切正常,与 Vulkan/render-node/模块加载顺序均无关) | 已修:按 `_v2` 名字 dlsym 这五个函数(`cuMemAlloc`/`cuMemFree`/`cuMemsetD32`/`cuMemcpyDtoH`/`cuMemcpyHtoD`,其余名字无 v2)。见探针源码 `PDP_CU_LOAD_V2` 注释 |
| 跨卡写(SM store 经 CUDA alias)后读回,窗口 16 MiB 之外仍是旧图案 | 本机实测(2026-12-05):SM store 经该 peer 映射**只落窗口前 16 MiB**——64 MiB 填充在 alias 读回与导出卡原生读回两路都只见前 16 MiB 新图案(两路一致 = 数据真没到,非缓存假象);同一路径上 driver 的 `cuMemsetD32` 落满 64 MiB 且原生视图也逐字正确;参考工具的批量写走 Vulkan copy engine(p2p_dmabuf.cpp),fork 生产拷贝同样(copy-engine mode),CUDA 路线用于 direct mode 的小缓冲 | 探针跨卡写填充改用 `cuMemsetD32`(每 chunk 一个常数,仍可查错位);SM kernel 写在 perf 段按 16 MiB/4 B 使用且计时前逐字验证。此为**机制记录行**:别的程序遇到同症状,先查是否 SM store 大块跨卡写 |

## 6. 回滚

出处:volta-dmabuf.md V3 "Undo"(重启即回 stock)+ 本单 3.2 的备份。

> **2026-12-06 起**:补丁模块的开机装载由 systemd 单元 `vf-xgpu-module` 接管(见 6.1)。
> 本节"重启即回原状"只在单元被 disable 之后成立;要回到第 2 节"模块不加载"的原状,
> 先 `sudo systemctl disable --now vf-xgpu-module`,再按本节卸载(或重启)。

- **手工换入的模块只在内存里**:3.8 的 `insmod` 不写任何磁盘文件。**重启即回到今日原状**——
  本机 `nvidia-custom.conf` blacklist 了 `nvidia_drm`,重启后它照旧不加载、无 `/dev/dri`,
  与探针开始前逐位一致(第 2 节"不加载的原因"行)。
- **不重启、仅卸载**:

  ```bash
  sudo systemctl stop display-manager   # 或接受桌面闪断
  sudo rmmod nvidia_drm
  sudo systemctl start display-manager
  ```

  之后回到"模块不加载"的原状(不重新 insmod stock——原状就是没有)。
- 若已按 3.8 的前置 `modprobe drm_kms_helper` 装入依赖:`rmmod nvidia_drm` 后可
  `modprobe -r drm_kms_helper`(无人使用时);重启同样清掉,与原状逐位一致。
- **仅当磁盘上的 stock 文件被意外改动时**(正常流程不会),用 3.2 的备份恢复并刷新依赖:

  ```bash
  sudo install -m 0644 "$HOME/nvidia-drm.ko.stock-580.196.11-$(uname -r)" \
    "/lib/modules/$(uname -r)/updates/dkms/nvidia-drm.ko"
  sudo depmod -a
  sudo sha256sum "/lib/modules/$(uname -r)/updates/dkms/nvidia-drm.ko"   # 与 3.2 记录一致
  ```

- **探针不需要卸载**:它是仓库内的文件与构建产物,`git clean` 级别即可,与系统无关。
- 若将来有人跑了 `vramshare-boot install`(**不在本单范围**),其文档化的退路是
  `sudo vramshare-boot uninstall --yes` 然后重启(boot-install.md;guide.md 步骤 10)。

### 6.1 开机装载单元 vf-xgpu-module:文件清单、启停与 2026-12-06 启动失败根因(2026-12-06)

Phase 1(vf-xgpu 的 dma-buf 窗口)要求补丁模块在桌面起来之前在位,手工 3.8 换成了开机
自动装载。**stock 模块的磁盘文件与 3.2 备份仍一字未动**;改动只有下面三个新文件。

**文件清单**:

| 文件 | 是什么 | 核对 |
|---|---|---|
| `/etc/systemd/system/vf-xgpu-module.service` | oneshot 单元,`RemainAfterExit=yes`:`After=systemd-modules-load.service local-fs.target`、`Before=display-manager.service`,`WantedBy=multi-user.target`,**enabled** | `systemctl cat vf-xgpu-module` |
| `/usr/local/sbin/vf-xgpu-load` | 装载脚本(0755 root:root,POSIX sh):幂等——`/sys/module/nvidia_drm` 在且带 `peer_vidmem_dmabuf` 参数文件即 exit 0;nvidia_drm 在但没有该参数(stock 被别处加载)则拒绝 | `sh -n` 通过 |
| `/usr/local/lib/vf-xgpu/nvidia-drm.ko` | 补丁模块副本(5,332,352 B,与 `~/nv580-src` 构建一致) | `cmp ~/nv580-src/nvidia-drm.ko` |

**启停与移除**:

- 禁用(开机不再装载):`sudo systemctl disable --now vf-xgpu-module`;内存里的补丁模块
  按第 6 节卸载(rmmod 或重启)。此后重启回到第 2 节"模块不加载、无 /dev/dri"的原状。
- 重新启用:`sudo systemctl enable --now vf-xgpu-module`(--now 即刻跑一次)。
- 彻底移除:disable 之后删单元文件 `sudo rm /etc/systemd/system/vf-xgpu-module.service
  && sudo systemctl daemon-reload`,再删脚本与模块副本两个文件(`~/nv580-src` 构建树保留)。

**2026-12-06 开机失败与真实根因**(journal / dmesg 原文在案):

- 症状:开机 15:22:02 单元 ExecStart status=1。stderr 两行:
  `insmod: ERROR: could not insert module /usr/local/lib/vf-xgpu/nvidia-drm.ko: Unknown symbol in module`
  与脚本自己的 `vf-xgpu: insmod failed - kernel updated without rebuilding the module? …`;
  内核侧 8 行 `nvidia_drm: Unknown symbol nvKmsKapi*(err -2)`。**`nvKmsKapi*` 是
  nvidia_modeset 的导出符号**,不是 nvidia.ko 的——缺的是依赖模块,与"内核更新未重建"
  无关(旧报错文本指向了错误的怀疑方向)。
- 真实根因:脚本旧第 19 行 `modprobe nvidia nvidia_modeset 2>/dev/null || true`。modprobe
  只取**一个**模块名,第二个词被当作前一模块的参数传递(`modprobe --dry-run -v cuse
  somebogusword` 打出 `insmod …/cuse.ko.xz somebogusword`,解析方式为证)。开机时 nvidia.ko
  已由 udev coldplug 先行装入(15:22:01,`systemd-udev-trigger`),modprobe 见其在内核即
  返回 0、参数根本不参与——**nvidia_modeset 从未被这条命令装载**,insmod 遂死于其符号;
  `2>/dev/null || true` 把这条无效命令静音。
- 现场复现(2026-12-06):停 display-manager,`rmmod nvidia_drm nvidia_modeset` 到与开机
  相同的态(nvidia+nvidia_uvm 在,modeset/drm 不在),跑旧行 → **rc=0 且
  `/sys/module/nvidia_modeset` 仍不存在**(静默无操作)。
- 修复(只改脚本,单元文件未动;幂等、响亮失败、POSIX sh 保持):依赖改为逐个显式装载
  `for dep in nvidia nvidia_modeset drm_kms_helper drm_ttm_helper`,每次失败打到 stderr,
  每模块至多 10 次、间隔 1 s 的有界重试(模块树在 local-fs 后即在盘,重试只为 udev 竞态
  兜底),10 次全败 exit 1;`modprobe`/`insmod` 一律绝对路径 `/usr/sbin/…`(root 的非登录
  shell PATH 未必含 sbin,2026-12-06 实测 `modprobe: 未找到命令`);insmod 失败文本改为
  指向 `dmesg` 的两类判据:Unknown symbol = 缺依赖模块,vermagic/section mismatch =
  内核移动,回 3.6 重建并复制。
- 修复后验证(2026-12-06,开机形态全程,桌面闪断两次):上述开机态 `systemctl restart
  vf-xgpu-module` → rc=0/SUCCESS,nvidia_modeset 由脚本自行装入,`peer_vidmem_dmabuf=Y`,
  `/dev/dri` 四节点(card0/card1/renderD128/renderD129);`systemctl start display-manager`
  → active,`nvidia-smi` 两卡(1070 + 3060,580.196.11);普通用户 `sg render -c 'ls
  /dev/dri'` 正常;模块在位时再 restart → `vf-xgpu: patched nvidia_drm already loaded`,
  rc=0(幂等);`bash tests/gpu/vf_xgpu.sh` 全套 PASS——装载循环未破坏跨卡管线。

**2026-12-06 邮箱时延稳定性取证(X17,与本单元同态)**:补丁模块经本单元装载、桌面在线的
同一状态下,vf-xgpu 邮箱的时延按 crate 内 gated 测试取证(证据与日志在
`~/pdp-evidence-2026-12-06-postswap/x17/`):

- 归因:早期 cargo harness 里 "~180 µs" 的往返与独立探针的 ~1.6 µs 之差,根因是
  `poll_recv` 的载荷取出——256 B 逐字节 WC 读,每读是独立 PCIe 事务(~0.72 µs,256 B
  实测 184.5 µs)。与内核调度无关:内核侧 `%globaltimer` 戳环 73,712 个样本最大间隔
  1.024 µs(无失度);与上下文无关:`VF_XGPU_CTX_AUDIT=1` 记录每卡恰一个 primary
  context,无 cuCtxCreate;与主机调度无关:每轮首个 ack 探读即命中。X17 后取出走驱动
  DtoH(256 B ~6.8 µs;u64 兜底 ~23 µs)。
- 稳定性数字(ResidentPoll,256 B,逐字节校验):单进程 2000 轮 soak p50 13.140 µs,
  p90 15.075,p99 34.619,max 57.131;五个独立进程复跑 p50 13.199/13.153/13.299/13.431/
  13.409,max 51.5-61.6——无一轮出现慢模态。StreamWaitValue 同修后 p50 ~21 µs。独立探针
  X15 P3 复测(100 轮)med 1.567 µs,机制未动。
- 条件:本单元在位(`peer_vidmem_dmabuf=Y`)、每卡恰一个 primary context(crate 只
  retain primary)、armed 期间接收卡无其他提交。细节在 `crates/vf-xgpu/src/mailbox.rs`
  的文档与 `gpu_mailbox_resident_timeline_ring` 测试(戳环直方图是常驻的取证装置)。

## 7. 诚实边界

- **Phase 0 只证机制**:换入补丁 `nvidia_drm` 后,"一张卡导出显存 dma-buf、另一张卡的内核
  驱动映射并经 PCIe 逐字正确搬运"这一内核/用户态机制成立。**vf 层的集成是 Phase 1**:
  本单不触碰 `libcuda`、`nvidia.ko`、vf 代码;CUDA 程序依旧看不见共享内存,
  `nvidia-smi topo -p2p r` 仍报 `NS`(how-it-works.md 原文)。探针通过不预言 vf 任何数字。
- **版本偏差如实声明**:VRAMShare 对闭源 580 的逐对实测在 **580.178.04**(volta-dmabuf.md);
  本机是 **580.196.11**。预置 diff 的 `patch --dry-run` 已于 2026-12-05 对本机源码核验通过,
  但"补丁能干净应用"不等于"这一组合他们测过"——一切结果按**本机证据**记录,不引申。
- **选项关闭时行为同 stock**(how-it-works.md:同拒绝、同日志行,他们查过),但注意本机的
  原状是模块**根本不加载**;换入"选项关"的模块仍与原状不同(会出现 `/dev/dri`)。Phase 0
  结束后按第 6 节回到原状。
- **BAR1 上限**:两卡均 256 MiB;Pascal 的窗口是固定的,可共享缓冲约 ≤200 MB(guide.md
  步骤 4)。ReBAR/扩窗(其 machine-setup.md 步骤 3,Turing+ 路线)**不在本单**,扩窗后的
  数字与本单数字不可比。
- **单向进行**:其 diff 注释自述(引 NVIDIA 警告)"Move data one way at a time: full-duplex
  traffic over BAR1 can deadlock";双方向并发只可按 V4 的屏障式写-only 形做;双向重读在某些
  主板上直接复位整机(volta-dmabuf.md Limits)。
- **IOMMU 偏差**:本机开机无 `iommu=pt`(guide.md 步骤 3 是其每次测试的前提)。条件步骤
  3.7 处理;未做时,探针结果必须注明"未在 iommu=pt 下"。
- **一切测量以探针输出为准**:吞吐、延迟、字校验全部取自探针的实际输出与日志;不 以"应该
  能到 X GB/s"式的假设代替测量(AGENTS.md 第 8 条)。"打印了东西"不是结果——逐字校验
  通过才算。

## 8. 步骤来源映射(供抽查)

| 本单步骤 | VRAMShare 出处 |
|---|---|
| 原理与"只换 nvidia_drm、stock libcuda/nvidia.ko 不动、选项关即 stock" | how-it-works.md("What this is, and what it is not"、"The change: one opt-in option in nvidia-drm");README.md("What it takes") |
| 3.1 克隆 | guide.md 步骤 1 |
| 3.2 备份 | 本单自设(其文档的回滚是重启;备份为额外保险,已声明) |
| 3.3 预置 diff / 子模块生成 diff | `scripts/boot/peer-vidmem-dmabuf-580.diff`(vramshare-boot 实际使用者);dmabuf-drivers.md "Building for another driver version" |
| 3.4 版本探测 + 复制 `/usr/src` 副本 | volta-dmabuf.md V2;dmabuf-drivers.md(`V=$(modinfo -F version nvidia)`) |
| 3.5 dkms.conf PATCH 检查 + `patch -p2` | dmabuf-drivers.md 同节(本机 PATCH 为空);正式应用命令同 |
| 3.6 make + `modinfo -F parm … \| grep peer` 及期望行 | volta-dmabuf.md V2 / guide.md 步骤 6(原文) |
| 3.7 `intel_iommu=on iommu=pt` + 验证 | guide.md 步骤 3(Intel 行原文) |
| 3.8 panic sysctl、停 display-manager、rmmod、insmod 三参数、参数读 `Y` | volta-dmabuf.md V3(原文);`nvidia-persistenced` 来自 `scripts/drv-test.sh`;参数名与 0400 权限来自其 diff 源码 `module_param_named` |
| 3.8 的 modprobe drm_kms_helper 依赖前置 | 本单自设(2026-12-05 实测补充;V3 假设 stock modprobe 路径,依赖自动进来) |
| 3.9 `/dev/dri` 节点与 nvidia-smi 健康检查 | guide.md 步骤 5/7 的期望(`nvidia-smi` 列两卡);节点检查为 V3 效果的落实 |
| 4 探针判据(导出方 `nvidia_drm`、`ALL OK` 语义) | guide.md 步骤 8 / volta-dmabuf.md V4 |
| 4 render 组补救 | guide.md 步骤 9(原文) |
| 5 "no common memory type"→ stock 在用 | guide.md 步骤 8 原文 |
| 5 wrong words → 主板不搬运对等流量 | volta-dmabuf.md Limits;README("does not work"行) |
| 6 重启回 stock;boot-install 的 uninstall | volta-dmabuf.md V3 "Undo";boot-install.md |
| 7 CUDA 仍无 P2P、选项关即 stock、单向警告 | how-it-works.md;其 diff 注释;volta-dmabuf.md Limits |

## 9. 自导入调查与 Phase 1 通道(2026-12-05 实测)

追加节(Phase 1 基础工作):第 1–8 节是 Phase 0 操作单,已先行成文并提交(`8d932db`);
本节补记同日晚些的自导入调查与通道实测,置于来源映射表之后。实验工作区完整副本在
`/home/ecjon/pdp-evidence-2026-12-05/e-matrix/`(原 `/tmp/pdp-e1`,仍在:实验程序源码与
二进制、输出、harness ICD json、`baseline-probe.log`)。

1. **EINVAL 根因(源码级)**:探针的自导入 EINVAL 不是闭源 RM 的拒绝——补丁在
   `nv_drm_gem_prime_import` 的同设备分支返回原 GEM 对象(NVKMS 类型),而包裹 ioctl
   `NVIDIA_GEM_EXPORT_DMABUF_MEMORY`(0x0d) 的入口检查 `nv_drm_gem_object_dma_buf_lookup`
   只接受 DMABUF 类型:类型不符即 EINVAL,RM 未被触及(dmesg 应见
   "Failed to lookup DMA-BUF GEM object for export")。
2. **E1(0x09 绕过,成功)**:同宗 ioctl `NVIDIA_GEM_EXPORT_NVKMS_MEMORY`(0x09) 恰好接受
   NVKMS 类型、调同一 `nvKms->exportMemory`——用 0x09 包裹自导入句柄,
   `cuImportExternalMemory` 收下,64 MiB 原生 VRAM 经自别名逐字节读回(实验程序与日志:
   证据目录 e-matrix/)。零代码改动;导出方别名是原生显存而非 BAR1 回环。
3. **E3(CUDA 侧导出,墙)**:`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED`(124) 两卡均 0——
   闭源 580/Pascal 无 CUDA 侧 dma-buf 导出,`cuMemGetHandleForAddressRange` 不可用;
   Vulkan 导出是必经之路。
4. **E6(CPU 通道,成功)**:vidmem dma-buf 的 `.mmap` 可用(CPU mmap 原始 fd,读 GPU 写入
   内容逐字精确;CPU 写入的标记经对端 GPU 导入可见;`msync` EINVAL 为无操作,一致性由
   映射本身保证)。vf 因此有一条不依赖 CUDA 的控制/校验通道。
5. **对 Phase 1 的含义**:透明跨卡拷贝的全部通道已实证——窗口放目的卡、源卡经对端别名写越
   (6.76 GB/s)、目的卡自别名本地拷回;>128 MiB 分块过窗。E2(改补丁)不需要。导出方选取按
   属性规则(BAR1/空闲 VRAM/方向速度),不写死卡名。
6. 本节的实验在补丁模块重装(3.8 三行 + 依赖前置)后进行,基线探针 PASS;模块仍在内存,
   重启即清。
7. **2026-12-06 晚换位复测**:用户将 RTX 3060 移至 x16 下行口(09:00.0;系统 NVMe 挪至
   0a:00.0),两卡下行均 x16/Gen3。探针复测(probe-postswap.log,第 124–126/155–157 行):
   跨越写 16 MiB 双向 **10.41**(入 1070)/**10.27**(入 3060)GB/s——此前的 6.76 并非
   BAR1 写上限,而是 3060 侧 x8 出口(每条跨越都有 3060 腿);现双向收敛于 Pascal BAR1
   写路径(Gen3 x16 有效带宽的 ~80%)。读越 2.63/2.64 GB/s 与 4 B 跳(5.120/4.096 µs)
   不变(BAR1 读吞吐与 PCIe RTT,与宽度无关);128 MiB 包络不变(BAR1 容量约束)。
   host-staged 基线同升 4.12/4.13→5.94/5.89 GB/s。宿主邮箱写入(CPU 经 BAR1 mmap 的
   posted write)单向 0.845 µs 级信令在同一布局下复测不变。证据:
   ~/pdp-evidence-2026-12-06-postswap/{probe-postswap.log,x17/}(README 的
   raw-crossing 行即引此数)。
