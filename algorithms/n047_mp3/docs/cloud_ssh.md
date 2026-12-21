# N047 华为云 ECS 与 SSH 接入

## 确认实例和费用

在华为云控制台打开「弹性云服务器 ECS → 实例」，先检查课程指定区域。如果已有课程实例，核对运行状态、镜像、弹性公网 IP（EIP）及登录账号。

需要新建时，可在「自定义购买」配置 Ubuntu 24.04 LTS、x86_64、2 vCPU、4 GiB 内存和约 40 GiB 系统盘。区域优先遵循课程要求。购买页分别核对实例、系统盘、EIP 和公网带宽的价格，复核订单总价后由账号持有人决定是否购买。 [Linux ECS 自定义购买](https://support.huaweicloud.com/qs-ecs/ecs_01_0103.html)

## 授权 SSH

1. 创建实例前，在同一区域用「数据加密服务 DEW → 密钥对管理 → 导入密钥对」导入 Windows 本机的 `$env:USERPROFILE\.ssh\n047_huaweicloud_ed25519.pub`。在 ECS 的登录凭证中选中导入的密钥对。 [导入密钥对](https://support.huaweicloud.com/intl/zh-cn/usermanual-ecs/ecs_13_0204.html)
2. 已有实例且可通过控制台登录时，可向目标 Linux 用户的 `~/.ssh/authorized_keys` 追加公钥。以该用户运行 `install -d -m 700 ~/.ssh`，追加后执行 `chmod 600 ~/.ssh/authorized_keys`。
3. 在 ECS 安全组入方向添加 TCP 22（有自定义端口时使用实际端口），源地址设为本机出口公网 IPv4 的 `/32`。课程 VPN 或换网导致出口变化时须更新规则。 [Linux ECS 登录方式](https://support.huaweicloud.com/usermanual-ecs/zh-cn_topic_0013771089.html)
4. 已能通过控制台登录时，运行 `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`，记录服务器主机公钥的 SHA256 指纹。新建的密钥登录实例可在「更多 → 获取控制台日志」查找启动时 cloud-init 输出的 ED25519 主机指纹。首次 SSH 登录时核对该指纹。 [获取控制台日志](https://support.huaweicloud.com/usermanual-ecs/ecs_03_0154.html)

将已授权的 EIP、实际用户名、SSH 端口和主机指纹提供给项目协作者。专用本机私钥为 `$env:USERPROFILE\.ssh\n047_huaweicloud_ed25519`，由本机 Windows ACL 限制访问，供本机 OpenSSH 直接使用。结束课程演示后可撤销该公钥授权。

## 联通后进行只读核查

在 Windows PowerShell 中设置实际值。第一次登录请在核对控制台指纹后接受主机密钥。

```powershell
$n047Eip = '替换为实例 EIP'
$n047Port = 22
$n047User = '替换为实例登录用户'
Test-NetConnection -ComputerName $n047Eip -Port $n047Port
ssh -o IdentitiesOnly=yes -p $n047Port -i "$env:USERPROFILE\.ssh\n047_huaweicloud_ed25519" "$n047User@$n047Eip" 'id; uname -m; cat /etc/os-release; free -h; df -h /; docker --version; docker compose version; nginx -v'
```

SSH 建立后核对系统、磁盘、内存、Docker、Compose 和 Nginx，再在经授权的项目目录内进行部署。演示可先通过 SSH 端口转发访问绑定在 ECS 回环地址的服务。
