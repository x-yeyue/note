# Ajax入门

Asynchronous JavaScript And XML，**异步** 的 JavaScrpit 的 XML。

作用:
- 数据交换: 通过 Ajax 可以给服务器发送请求，并获取服务器响应的数据。
- 异步交互: 可以在 *不重新加载整个页面* 的情况下，与服务器交换数据并 *更新部分网页* 的技术，如: 搜索联想，用户名是否可用的校验等等。

> [!tip] XML
> XML: Extensible Markup Language 可扩展标记语言，本质是一种数据格式，可以用来存储复杂的数据结构。

# Axios

Axios 是对原生的 Ajax 进行了封装，简化书写，快速开发。

官网: https://axios.org.cn/

步骤:
- 引入 Axios 的 js 文件(参照官网)
  `<script src="https://unpkg.com.cn/axios/dist/axios.min.js"></script>`
- 使用 Axios 发送请求，并能获取相应结构
  ```js
  axios({
      method: 'GET',
      url: 'https://web-server.itheima.net/emps/list'
  }).then((result) => { // 成功回调函数
      console.log(result.data);
  }).catch((err) => { // 失败回调函数
      alert(err);
  });
  ```

案例:

```html
<body>
    
    <input type="button" value="获取数据GET" id="btnGet">
    <input type="button" value="操作数据POST" id="btnPost">

    <!-- <script src="js/axios.js"></script> -->
    <script src="https://unpkg.com/axios/dist/axios.min.js"></script>
    <script>
        //发送GET请求
        document.querySelector('#btnGet').addEventListener('click', () => {
            axios({
                url: "https://mock.apifox.cn/m1/3083103-0-default/emps/list",
                method: "GET"
            }).then((result) => { // 成功回调
                console.log(result.data);
            }).catch((err) => { // 失败回调
                console.log(err);
            })
        })
        
        //发送POST请求
        document.querySelector('#btnPost').addEventListener('click', () => {
            axios({
                url: "https://mock.apifox.cn/m1/3083103-0-default/emps/update",
                method: "POST",
                data: "id=1" // POST请求体
            }).then((result) => { // 成功回调
                console.log(result.data);
            }).catch((err) => { // 失败回调
                console.log(err);
            })
        })
    </script>
</body>
```

## 请求方式别名

为了方便，Axios 为所有支持的请求方式提供了别名。

格式: `axios.请求方式(url [, data [, config]])`

```js
axios.get('https://mock.apifox.cn/m1/3083103-0-default/emps/list').then((result) => {
	console.log(result.data);
}).catch((err) => {
	console.log(err);
});

axios.post('https://mock.apifox.cn/m1/3083103-0-default/emps/update', 'id=1').then((result) => {
	console.log(result.data);
}).catch((err) => {
	console.log(err);
});
```

## async & await

可以通过 `async`、`await` 可以让异步变为同步操作。

`async` 就是来声明一个异步方法，`await` 是用来等待异步任务执行。

```js
methods: {
	async search(){
		// 根据用户输入的搜索条件，基于 axios 发送异步请求到服务器...
		let result = await axios.get('.....');  // 等待服务器返回数据。 异步 -> 同步
		this.employees = result.data.data;
	}
}
// 可读性强、便于维护
```

> [!warning] 注意
> `await` 关键字只在 `async` 函数内有效，`await` 关键字取代 `then` 函数，等待获取到请求成功的结果值。

# 案例

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>Tlias智能学习辅助系统</title>
    <style>
        /* 导航栏样式 */
        .navbar {
            background-color: #b5b3b3; /* 灰色背景 */
            
            display: flex; /* flex弹性布局 */
            justify-content: space-between; /* 左右对齐 */

            padding: 10px; /* 内边距 */
            align-items: center; /* 垂直居中 */
        }
        .navbar h1 {
            margin: 0; /* 移除默认的上下外边距 */
            font-weight: bold; /* 加粗 */
            color: white;
            /* 设置字体为楷体 */
            font-family: "楷体";
        }
        .navbar a {
            color: white; /* 链接颜色为白色 */
            text-decoration: none; /* 移除下划线 */
        }

        /* 搜索表单样式 */
        .search-form {
            display: flex;
            flex-wrap: nowrap;
            align-items: center;
            gap: 10px; /* 控件之间的间距 */
            margin: 20px 0;
        }
        .search-form input[type="text"], .search-form select {
            padding: 5px; /* 输入框内边距 */
            width: 260px; /* 宽度 */
        }
        .search-form button {
            padding: 5px 15px; /* 按钮内边距 */
        }

        /* 表格样式 */
        table {
            width: 100%;
            border-collapse: collapse;
        }
        th, td {
            border: 1px solid #ddd; /* 边框 */
            padding: 8px; /* 单元格内边距 */
            text-align: center; /* 左对齐 */
        }
        th {
            background-color: #f2f2f2;
            font-weight: bold;
        }
        .avatar {
            width: 30px;
            height: 30px;
        }

        /* 页脚样式 */
        .footer {
            background-color: #b5b3b3; /* 灰色背景 */
            color: white; /* 白色文字 */
            text-align: center; /* 居中文本 */
            padding: 10px 0; /* 上下内边距 */
            margin-top: 30px;
        }

        #container {
            width: 80%; /* 宽度为80% */
            margin: 0 auto; /* 水平居中 */
        }
    </style>
</head>
<body>
    <div id="container">
        <!-- 顶部导航栏 -->
        <div class="navbar">
            <h1>Tlias智能学习辅助系统</h1>
            <a href="#">退出登录</a>
        </div>
        <!-- 搜索表单区域 -->
        <form class="search-form" action="/search" method="post">
            <label for="name">姓名：</label>
            <input type="text" id="name" name="name" placeholder="请输入姓名" v-model = "searchForm.name">

            <label for="gender">性别：</label>
            <select id="gender" name="gender" v-model = "searchForm.gender">
                <option value=""></option>
                <option value="1">男</option>
                <option value="2">女</option>
            </select>

            <label for="position">职位：</label>
            <select id="position" name="position" v-model = "searchForm.job">
                <option value=""></option>
                <option value="1">班主任</option>
                <option value="2">讲师</option>
                <option value="3">学工主管</option>
                <option value="4">教研主管</option>
                <option value="5">咨询师</option>
            </select>

            <button type="button" @click="search()">查询</button>
            <button type="button" @click="clear()">清空</button>
        </form>

        <!-- 表格展示区 -->
        <table>
            <!-- 表头 -->
            <thead>
                <tr>
                    <th>序号</th>
                    <th>姓名</th>
                    <th>性别</th>
                    <th>头像</th>
                    <th>职位</th>
                    <th>入职日期</th>
                    <th>最后操作时间</th>
                    <th>操作</th>
                </tr>
            </thead>

            <!-- 表格主体内容 -->
            <tbody>
                <tr v-for="(it, inx) in empList" :key="it.id">
                    <td>{{inx + 1}}</td>
                    <td>{{it.name}}</td>
                    <td>{{it.gender == 1 ? "男" : "女"}}</td>
                    <td><img class="avatar" :src="it.image" :alt="it.name"></td>
                    <td>
                        <!-- <span v-if="it.job == 1">班主任</span>
                        <span v-else-if="it.job == 2">讲师</span>
                        <span v-else-if="it.job == 3">学工主管</span>
                        <span v-else-if="it.job == 4">教研主管</span>
                        <span v-else-if="it.job == 5">咨询师</span>
                        <span v-else>未知</span> -->
                        <span v-show = "it.job == 1">班主任</span>
                        <span v-show = "it.job == 2">讲师</span>
                        <span v-show = "it.job == 3">学工主管</span>
                        <span v-show = "it.job == 4">教研主管</span>
                        <span v-show = "it.job == 5">咨询师</span>
                    </td>
                    <td>{{it.entrydate}}</td>
                    <td>{{it.updatetime}}</td>
                    <td class = "action-buttons">
                        <button type = "button">编辑</button>
                        <button type = "button">删除</button>
                    </td>
                </tr>
            </tbody>
        </table>

        <!-- 页脚版权区域 -->
        <footer class="footer">
            <p>江苏传智播客教育科技股份有限公司</p>
            <p>版权所有 Copyright 2006-2024 All Rights Reserved</p>
        </footer>
    </div>
    
    <script src="js/axios.js"></script>
    <script type="module">
      import { createApp } from 'https://unpkg.com/vue@3/dist/vue.esm-browser.js'

      createApp({
        data() {
          return {
            empList: [
              
            ],
            searchForm: {
                name: "",
                gender: "",
                job: ""
            }
          }
        },
        methods:{
            async search(){
                // 发送ajax异步请求，获取数据
                // axios.get(
                //     `https://web-server.itheima.net/emps/list?name=${this.searchForm.name}&gender=${this.searchForm.gender}&job=${this.searchForm.job}`
                // ).then((result) => {
                //     this.empList = result.data.data;
                // }).catch((err) => {
                //     console.log(err);
                // })

                let result = await axios.get(`https://web-server.itheima.net/emps/list?name=${this.searchForm.name}&gender=${this.searchForm.gender}&job=${this.searchForm.job}`);
                // console.log(result);
                this.empList = result.data.data;
            },
            clear(){
                // 清空表单项的数据
                this.searchForm = {name : "", gender : "", job : ""};
                // console.log("cleared");
                this.search();
            }
        },
        // 钩子函数
        mounted(){
            this.search();
        }
      }).mount('#container')
    </script>

</body>
</html>
```