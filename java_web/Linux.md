# 目录

`/` 是所有目录的定点。

- `bin`: 存放二进制可执行文件
- `boot`: 存放系统引导时使用的各种文件
- `dev`: 存放设备文件
- `etc`: **存放系统配置文件**
- `home`: 存放系统用户文件
- `lib`: 存放程序所运行的共享库和内核模块
- `opt`: 额外安装的可选应用程序包所放置的位置
- `root`: **超级用户目录**
- `sbin`: 存放二进制可执行文件，只有root用户才能访问
- `tmp`: 存放临时文件
- `usr`: **存放系统应用程序**
- `var`: 存放运行时需要改变数据的文件，例如日志文件

> [!tip]
> Linux系统中的路径 `/itheima` 与 `itheima` 有什么区别?
> - `/itheima` 是绝对路径，指根目录 `/` 下的 `itheima` 目录
> - `itmeima` 是绝对路径，是指当前目录下的 `itmeima` 目录

# 常用命令

Linux 命令格式: `command [-options] [parameter]`
- `command`: 命令名
- `[-options]`: 选项，可以用来对命令进行控制，也可以省略(可选)
- `[parameter]`: 参数，任意个(可选)

> [!tip] 使用技巧
> - Tab键自动补全
> - 连续两次Tab键，给出操作提示
> - 使用上下箭头快速调出使用过的命令
> - 使用 `clear` 命令或 `ctrl + l` 快捷键实现清屏

## 目录操作 

### ls

显示指定目录下的内容。

语法: `ls [-al] [dir]`
- `-a`: 显示所有文件及目录(`.` 开头的隐藏文件也会列出)
- `-l`: 除文件名外，同时将文件类型(`d` 表示目录，`-` 表示文件)、权限、拥有者、文件大小等信息详细列出
- `dir`: 目录，不指定默认当前目录

> [!tip]
> 由于 `ls` 命令经常要加入 `-l` 选项，所以 Linux 为 `ls -l` 命令提供了简写 `ll`。

### cd

用于切换当前目录工作目录，即进入指定目录。

语法: `cd [dir]`

说明:
- `.`: 表示当前目录
- `..`: 表示目前用户位置的上级目录
- `~`: 表示用户的 home 目录

举例:
- `cd ..`: 切换到当前目录的上一级目录
- `cd ~`: 切换到用户的 home 目录
- `cd /usr/local`: 切换到 `/usr/local` 目录
- `cd -`: 切换到上一次所在目录

### mkdir

创建目录。

语法: `mkdir [-p] dirName`
- `-p`: 确保目录名称存在，不存在的就创建一个。通过此选项，可以实现多层目录同时创建

举例:
- `mkdir itcast`: 在当前目录下，建立一个名为 itcast 的子目录
- `mkdir -p itcast/test`: 在 itcast 目录中创建 test 子目录，若 itcast 目录不存在，则创建一个

### rm

删除文件或目录。

语法: `rm [-rf] name`
- `-r`: 将目录及目录中所有文件(目录)逐一删除，即递归删除
- `-f`: 无需确认，直接删除

举例:
- `rm -r itcast/`: 删除名为 itcast 的目录和目录中的所有文件，删除前需确认
- `rm -rf itcast/`: 无需确认，直接删除名为 itcast 的目录和目录中的所有文件
- `rm -f hello.txt`: 无需确认，直接删除 `hello.txt` 文件

## 文件操作命令

### cat

用于显示文件的所有内容。

语法: `cat [-n] fileName`
- `-n`: 由1开始对所有输出的行数编号

举例:
- `cat /etc/profile`: 查看 `/etc` 目录下的 `profile` 文件内容

> [!tip]
> `cat` 命令会一次性将文件的所有内容输出，所以并不适合查看大文件，适合查看小文件。

### more

以分页的形式显示文件内容。

语法: `mroe fileName`

操作说明:
- `Enter`: 向下滚动一行
- `Space`: 向下滚动一屏
- `b`: 返回上一屏
- `q` 或 `Ctrl+C`: 退出 more

举例:
- `more /etc/profile`: 以分页方式显示 `/etc` 目录下的 `profile` 文件内容

### head

查看文件开头的内容。

语法: `head [-n] fileName`
- `-n`: 输出文件开头的 n 行内容

举例:
- `head a.log`: 默认显示 `a.log` 文件开头的 10 行内容
- `head -20 a.log`: 显示 `a.log` 文件开头的 20 行内容

### tail

查看文件末尾的内容。

语法: `tail [-nf] fileName`
- `-n`: 输出文件开头的 n 行内容
- `-f`: 动态读取文件末尾内容并显示，通常用于日志文件的内容输出

举例:
- `tail a.log`: 默认显示 `a.log` 文件末尾 10 行的内容
- `tail -20 a.log`: 显示 `a.log` 文件末尾 20 行的内容
- `tail -f a.log`: 动态读取 `a.log` 文件末尾内容并显示(实时刷新)

## 拷贝移动命令

### cp

用于复制文件或目录。

语法: `cp [-r] source dest`
- `-r`: 如果复制的是目录需要使用此选项，此时将复制该目录下所有的子目录和文件

举例: 
- `cp hello.txt itcast/`: 将 `hello.txt` 复制到 `itcast` 目录中
- `cp hello.txt ./hi.txt`: 将 `hello.txt` 复制到当前目录，并改名为 `hi.txt`
- `cp -r itcast/ ./itheima/`: 将 `itcast` 目录和目录下所有文件复制到 `itheima` 目录下
- `cp -r itcast/* ./itheima/`: 将 `itcast` 目录下所有文件复制到 `itheima` 目录下

### mv

为文件或目录 *重命名*、或将文件或目录 *移动* 到其他位置(*第二个参数是已存在的目录时执行移动*)

语法: `mv source dest`

举例:
- `mv hello.txt hi.txt`: 将 `hello.txt` 改名为 `hi.txt`
- `mv hi.txt itheima/`: 将文件 `hi.txt` 移动到 `itmeima` 目录中
- `mv hi.txt itheima/hello.txt`: 将 `hi.txt` 移动到 `itheima` 目录中，并改名为 `hello.txt`
- `mv itcast/ itheima/`: 如果 `itheima` 目录不存在，将 `itcast` 目录改名为 `itheima`
- `mv itcast/ itheima/`: 如果 `itheima` 目录存在，将 `itcast` 目录移动到 `itheima` 目录中

## 打包压缩命令

### tar

对文件进行打包、解包、压缩、解压

语法: `tar [-zcxvf] fileName [files]`
- `-z`: z 代表 `gzip`，通过 `gzip` 命令处理文件，`gzip` 可以对文件压缩或解压
- `-c`: c 代表 `create`，即创建新的包文件
- `-x`: x 代表 `extract`，实现从包文件中还原文件
- `-v`: v 代表 `verbose`，显示命令的执行过程
- `-f`: f 代表 `file`，用于指定文件的名称

打包:
- `tar -cvf hello.tar hello`: 将当前目录下的 `hello` 打包，打包后的文件名为 `hello.tar`
- `tar -zcvf hello.tar.gz hello`: 将当前目录下的 `hello` 打包并压缩，打包后的文件名为 `hello.tar.gz`

解压:
- `tar -xvf hello.tar`: 将 `hello.tar` 文件进行解包，并将解包后的文件放在当前目录
- `tar -zxvf hello.tar.gz`: 将 `hello.tar.gz` 文件进行解压，并解压后的文件放在当前目录
- `tar -zxvf hello.tar.gz -C /usr/local`: 将 `hello.tar.gz` 文件进行解压，解压到指定的 `/usr/local` 目录中

> [!tip]
> 包文件后缀为 `.tar` 表示只是完成了打包，并没有压缩。
> 
> 包文件后缀为 `.tar.gz` 表示打包的同时还进行了压缩。

## 文件编辑命令

### vi

`vi` 命令是 linux 系统提供的一个文本编辑工具，可以对文件内容进行编辑，类似于 Windows 中的记事本。

语法: `vi fileName`

> [!tip]
> `vim` 是从 `vi` 发展来的一个功能更强大的文本编辑工具，在编辑文件时可以对文本内容进行着色。
>  

### vim

对文件内容进行编辑，vim是一个文本编辑器。

语法: `vim fileName`

![linux_常用命令_vim_01](img/linux_常用命令_vim_01.svg)

|   命令模式指令    | 含义                   |
| :---------: | -------------------- |
|    `gg`     | 定位到文本内容的第一行          |
|     `G`     | 定位到文本内容的最后一行         |
|    `dd`     | 删除光标所在行的数据           |
|    `ndd`    | 删除当前光标所在行及之后的 n 行数据  |
|     `u`     | 撤销操作                 |
| `i` `a` `o` | 进入插入模式(进入后光标所在的位置不同) |

|   底行模式命令    | 含义       |
| :---------: | -------- |
|    `:wq`    | 保存并退出    |
|    `:q!`    | 不保存退出    |
|  `:set nu`  | 显示行号     |
| `:set nonu` | 取消行号显示   |
|    `:n`     | 定位到底 n 行 |

## 查找命令

### find

在指定目录下查找文件。

语法: `find dirName -option fileName`

举例:
- `find . -name "*.log"`: 在当前目录及其子目录下查找 `.log` 结尾文件
- `find /itcast -name "*.log"`: 在 `/itcast` 目录及其子目录下查找 `.log` 结尾的文件 

### grep

从指定文件中查找指定的文本内容。

语法: `grep [-inAB] word fileName`
- `-i`: 检索的关键词忽略(ignore)大小写
- `-n`: 显示关键词所在的这一行的行号
- `-A`: 输出关键词所在行及之后(After)的几行
  如: `-A5` 表示输出关键词所在行之后的 5 行记录
- `-B`: 输出关键词所在行及之前(Before)的几行
  如: `-B5` 表示输出关键词所在行之前的 5 行记录

举例:
- `grep Hello HelloWorld.java`: 查找 `HelloWorld.java` 文件中出现的 `Hello` 字符串的位置
-  `grep hello *.java`: 查找当前目录中所有 `.java` 结尾的文件中包含 `hello` 字符串的位置

## 其他命令

### history

查看历史记录。

### pwd

查看当前所在目录路径。

# Linux 软件安装

## 安装 JDK

操作步骤:
1. 使用 FinalShell 自带的上传工具将 jdk 的二进制发布包上传到 Linux
2. 解压安装包，命令为 `tar -zxvf jdk-....tar.gz -C /usr/local`
3. 配置环境变量，使用 `vim` 命令修改 `/etc/profile` 文件，在文件末尾加入如下配置
   ```bash
   export JAVA_HOME=/usr/local/jdk-.....
   export PATH=$JAVA_HOME/bin:$PATH
   ```
4. 重新加载 profile 文件，使更改的配置立即生效，命令为 `source /etc/profile`
5. 检查安装是否成功，命令为 `java -version`

## 安装 MySQL

安装:

```bash
sudo apt update
sudo apt install mysql-server
```

启动服务:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now mysql
sudo systemctl status mysql
```

登录MySQL:

```bash
sudo mysql
```

设置 root 密码:

```sql
ALTER USER 'root'@'localhost' IDENTIFIED WITH caching_sha2_password BY 'password';
FLUSH PRIVILEGES;
EXIT;
```

测试本机密码登录:

```bash
sudo mysql -uroot -p
# 输入密码
```

创建远程访问用户:

```sql
CREATE USER 'app'@'%' IDENTIFIED BY 'password';
GRANT ALL PRIVILEGES ON *.* TO 'app'@'%';
FLUSH PRIVILEGES;
EXIT;
```

`'%'`: 允许任意主机; 可改成 `192.168.%` 或指定 IP

### 防火墙操作

开启防火墙，并放行指定端口，使同一局域网下其他计算机可以通过 SSH 访问 Ubuntu 的 MySQL。

- 查看防火墙状态: `sudo ufw status` `sudo ufw status verbose`
- 开启防火墙: `sudo ufw enable`
- 关闭防火墙: `sudo ufw disable`
- 查看规则编号: `sudo ufw status numbered`
- 开放指定端口: `sudo ufw allow 8080/tcp`
- 关闭指定端口: `sudo ufw delete allow 8080/tcp`
- 只允许某网段访问端口: `sudo ufw allow from 192.168.0.0/16 to any port 3306 proto tcp`
- 放行 SSH 连接: `sudo ufw allow OpenSSH` `sudo ufw allow 22/tcp`

查防火墙状态:

```bash
sudo ufw status
```

开启防火墙:

```bash
# 如果提示可能断开 ssh 链接，则要先开启 防火墙的 ssh 端口
# sudo ufw allow OpenSSH 或 sudo ufw allow 22/tcp
# 按需要 开启 3306 端口
# sudo ufw allow 3306/tcp
sudo ufw enable
```

重新查看防火墙状态。

查 MySQL 监听:

```bash
sudo ss -lntp | grep 3306
# 127.0.0.1 仅监听本机，其他计算机无法访问本机 MySQL
# 默认 bind-address = 127.0.0.1

# sudo vim /etc/mysql/mysql.conf.d/mysqld.conf
# 修改 bind-address = 127.0.0.1  -> bind-address = 0.0.0.0
# 重启 mysql 服务
# sudo systemctl restart mysql
# 再次检查防火墙状态
```

## 安装 Nginx

```bash
sudo apt update
sudo apt install nginx
sudo systemctl enable --now nginx
sudo systemctl status nginx
```

防火墙开放 80 端口。

```bash
sudo ufw allow 80/tcp
```

# 项目部署

## 前端项目部署

将前端打包好的项目文件放至 `/var/www/html` 或 `/usr/share/nginx/html` 下(该方法适用于通过 `apt` 安装 nginx)。

启动 nginx 测试 `sudo systemctl start nginx`

修改 `/etc/nginx/nginx.conf` 的配置信息。

修改后通过 `sudo nginx -t` 测试语法错误并更正错误，直至无错误。

重载 nginx 配置信息 `sudo systemctl reload nginx`

## 后端项目部署

执行 maven 的父工程中的 `package` 生命周期，对项目进行打包(打包之前，先连上服务器数据库，先测试通过)。

在 linux 服务器的 `/usr/local` 目录下，创建一个目录 `tlias-app`，将 jar 包上传到服务器的 `/usr/local/tlias-app` 目录中。

然后再命令行执行命令，运行 jar 包: `java -jar xxx.jar`

> [!tip]
> 当提示权限不足时可以用 `sudo chown -R userName:userName /usr/local/tlias-app` 命令给登录的用户写权限。