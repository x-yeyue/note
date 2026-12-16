# Vue 基础

Vue 是一款用于 *构建用户界面* 的 *渐进式* 的 JavaScript 框架。

框架: 一套完整的项目解决方案，用于快速构建项目。

优点: 大大提升前端项目的开发效率。

缺点:需要理解记忆框架的使用规则。

## 快速入门

基于数据渲染出用户看到的页面数据驱动视图。

需求: 给出 `message = 'Hello Vue'`，将该数据展现在页面中。

准备:
- 引入 Vue 模块
- 创建 Vue 程序的应用实例
- 准备元素 `div`，被 Vue 控制

```html
<div id="app">
	
</div>
<script type="module">
	import { createApp } from 'https://unpkg.com/vue@3/dist/vue.esm-browser.js';
	createApp({
	
	
	
	}).mount("#app")
</script>
```

数据驱动视图
- 准备数据
- 通过差值表达式渲染页面

```html
<div id="app">
	<h1>{{message}}</h1>
</div>
<script type="module">
	import { createApp } from 'https://unpkg.com/vue@3/dist/vue.esm-browser.js';
	createApp({
		data() {
			return {
				message: "Hello Vue"
			}
		}
	}).mount("#app")
</script>
```

## 常用指令

指令: HTML 标签上带有 `v-` 前缀的特殊属性，不同的指令具有不同的含义，可以实现不同的功能。

```html
<p v-xxx="..."> ... </p>
```

|           指令            |                作用                 |
| :---------------------: | :-------------------------------: |
|         `v-for`         |        列表渲染，遍历容器的元素或者对象的属性        |
|        `v-bind`         | 为 HTML 标签绑定属性值，如设置 `heml`，css 样式等 |
| `v-if/v-else-if/v-else` |  条件性的渲染某元素，绑定为 `true` 时渲染，否则不渲染   |
|        `v-show`         | 根据条件展示某元素，区别在于切换的是 `display` 属性的值 |
|        `v-model`        |          在表单元素上创建双向数据绑定           |
|         `v-on`          |           为 HTML 标签绑定事件           |

### v-for

列表渲染、遍历容器的元素或者对象的属性。

语法: `<tr v-for="(item, index) in items" :key="item.id">{{item}}</tr>`
- `items` 为遍历的数组
- `item` 为遍历出来的元素
- `index` 为索引/下标，从 0 开始；可以省略，省略 `index` 语法 `v-for="item in items"`
- `key` 给元素添加的唯一标识，便于 vue 进行列表项的正确排序复用，提升渲染性能。
  推荐使用 `id` 作为 `key`(唯一)，不推荐使用 `index` 作为 `key`(会变化，不对应)

> [!warning] 注意
> 遍历的数组，必须在 `data` 中定义；要想让哪个标签循环展示多次，就在哪个标签上使用 `v-for` 指令。

### v-bind

动态为 HTML 标签绑定属性值，如设置 `href` `src` `style` 等。

语法: `v-bind:属性名="属性值"`

```html
<img v-bind:src="item.image" width="30px">
```

简化: `:属性名="属性值"`

```html
<img :src="item.image" width="30px">
```

> [!warning] 注意
> 动态的为标签的属性绑定值，不能使用差值表达式，得使用 `v-bind` 指令。且绑定的数据，必须在 `data` 中定义。

### v-if & v-show

这两类指定，都是用来控制元素的显示与隐藏。

`v-if`
- 语法: `v-if="表达式"` 表达式值为 `true` 显示，`false` 隐藏
- 原理: 基于条件判断，来控制创建或移除元素节点(条件渲染)
- 场景: 要么显示，要么不显示，不频繁显示的场景
- 其它: 可以配合 `v-else-if` `v-else` 进行链式调用条件判断 

```html
<span v-if="gender == 1">男生</span>
<span v-else-if="gender == 2">女生</span>
<span v-else>未知</span>
```

`v-show`
- 语法: `v-show="表达式"` 表达式值为 `ture` 显示，`false` 隐藏
- 原理: 基于 CSS 样式 `display` 来控制显示与隐藏
- 场景: 频繁切换显示隐藏的场景

> [!warning] 注意
> `v-else-if` 必须出现在 `v-if` 之后，可以出现多个；`v-else` 必须出现在 `v-if` `v-else-if` 之后。

### v-model

在表单元素上使用，**双向数据绑定**，方便 *获取* 或 *设置* 表单项数据。

语法: `v-model="变量名"`

```html
<input type="text" id="name" v-model="searchForm.name">
```

```vue
createApp({
	data() {
		return {
			// 定义数据模型，采集员工搜索表单数据
			searchForm: {
				name: '',
				gender: '',
				job: ''
			}
		}
	}
}).mount('#container')
```

> [!warning] 注意
> `v-model` 中绑定的变量，必须在 `data` 中定义。

### v-on

为 html 标签绑定事件(添加事件监听)

语法: `v-on:事件名="方法名"`

简写: `@事件名="..."`

```html
<div id="app">
	<button type="button" v-on:click="handle">点我</button>
	<button type="button" @click="handle">再点我</button>
</div>
```

```vue
const app = createAPP({
	data() {
		// ...
	},
	methods: {
		handle() {
			console.log("试试就试试")
		}
	},
}).mount("#app")
```

> [!warning] 注意
> `methods` 函数中的 `this` 指向 Vue 实例，可以通过 `this` 获取到 `data` 中定义的数据。

# Vue 生命周期

生命周期的八个阶段: 每触发一个生命周期事件，会执行一个生命周期方法(钩子)。

|       状态        | 阶段周期  |
| :-------------: | :---: |
| `beforeCreate`  |  创建前  |
|    `created`    |  创建后  |
|  `beforeMount`  |  载入前  |
|    `mounted`    | 挂在完成  |
| `beforeUpdate`  | 数据更新前 |
|    `updated`    | 数据更新后 |
| `beforeUnmount` | 组件销毁前 |
|   `unmounted`   | 组件销毁后 |

样例:

```html
<script type="module">
	import { createApp } from 'https://.../vue.esm-browser.js'
	const app = createApp({
		data() {
			return {
				message: "Hello Vue"
			}
		},
		// 生命周期-钩子函数 mounted
		mounted() {
			console.log('Vue挂载完毕，发送请求获取数据...');
		}
	}).mount('#app');
</script>
```

# Vue 工程化

> [!tip] 工程化
> 在企业级的前端项目开发中，把前端开发所需的工具、技术、流程、经验等进行规范化、标准化。
> 统一规范、提高复用、便于维护

## 环境准备

> [!tip] create-vue
> create-vue 是 Vue 官方提供的最新的脚手架工具，用于快速生成一个工程化的 Vue 项目。

create-vue 提供了如下功能:
- 统一的目录结构
- 本地调试
- 热部署
- 单元测试
- 集成打包上线

依赖环境: NodeJS

设置 npm 全局默认下载路径
```bash
npm config set prefix "D:\develop\npm"
```

切换为淘宝镜像:
```bash
npm config set registry https://registry.npmmirror.com
```

## Vue项目

### 创建

创建一个工程化的 Vue 项目，执行命令: `npm create vue@3.3.4`

> [!tip]
> 第一次执行上述命令，将会自动安装并执行 create-vue。
> 
> 后续执行该命令会创建 Vue 工程化项目。
> 
> 若没有指定 `@3.3.4` 则默认安装最新版。

按照提示执行即可。

![vue_Vue工程化_Vue项目-创建1](img/vue_Vue工程化_Vue项目1.png)

### 项目结构

```text
vue-project/
├── .vscode/                 # VS Code 配置目录
├── node_modules/            # 下载的第三方包存放目录(自动生成)
├── public/                  # 公共静态资源目录，存放不参与打包的文件(如 favicon.ico)
├── src/                     # 源代码存放目录（写代码的文件夹）
│   ├── assets/              # 静态资源目录，存放图片、字体...
│   ├── components/          # 组件目录，存放通用组件
│   ├── App.vue              # 根组件
│   └── main.js              # 入口文件 (创建 Vue 实例并挂载到 index.html)
├── .gitignore               # Git 忽略配置文件
├── index.html               # 页面入口 HTML
├── package-lock.json        # 依赖版本锁定文件(记录精确的包版本，保证团队一致)
├── package.json             # 项目配置文件，包括项目名、版本号、依赖包、版本等。
├── README.md                # 项目说明文件
└── vite.config.js           # Vue项目的配置信息，如：端口号、代理等
```

### 启动

执行命令: `npm run dev`

访问项目: 打开浏览器，访问对应的路径。

## 开发访问流程

![vue_Vue工程化_开发流程1](img/vue_Vue工程化_开发流程1.png)

### SFC的标准骨架

> [!tip] 单文件组件 SFC
> `*.vue` 是 Vue 项目中的组件文件，在 Vue 项目中也称为**单文件组件**(SFC，Single-File Components)。
> 
> Vue 的单文件组件会将一个组件的逻辑(JS)，模版(HTML)和样式(CSS)封装在同一个文件里(`*.vue`)

```vue
<!-- 逻辑层: 定义JS，控制模版部分的数据和行为 -->
<script setup> // setup: 设置 API 风格为 组合式

</script>


<!-- 结构层: 模板部分，控制的是页面的结构(HTML) -->
<template>

</template>


<!--样式层: 当前组件的CSS样式 -->
<style scoped> //scoped: 设置该样式仅在当前组件生效

</style>
```

样例:

```vue
<!-- 定义JS，控制模版部分的数据和行为 -->
<script setup>
import HelloWorld from './components/HelloWorld.vue'
import TheWelcome from './components/TheWelcome.vue'
</script>

<!-- 模板部分，控制的是页面的结构(HTML) -->
<template>
  <header>
    <img alt="Vue logo" class="logo" src="./assets/logo.svg" width="125" height="125" />

    <div class="wrapper">
      <HelloWorld msg="You did it!" />
    </div>
  </header>

  <main>
    <TheWelcome />
  </main>
</template>

<!-- 当前组件的CSS样式 -->
<style scoped>
header {
  line-height: 1.5;
}

.logo {
  display: block;
  margin: 0 auto 2rem;
}

@media (min-width: 1024px) {
  header {
    display: flex;
    place-items: center;
    padding-right: calc(var(--section-gap) / 2);
  }

  .logo {
    margin: 0 2rem 0 0;
  }

  header .wrapper {
    display: flex;
    place-items: flex-start;  
    flex-wrap: wrap;
  }
}
</style>

```

## API 风格

Vue 的组件有两个不同的风格: **选项式API** 和 **组合式API**

### 选项式 API

可以用包含多个选项的对象来描述组件的逻辑，如: `data`，`methods`，`mounted` 等。

选项定义的属性都会暴露在函数内部的 `this` 上，它会指向当前的组件实例。

```vue
<script>
export default {
	data(){ // 声明响应式对象
		return {
			count: 0
		}
	},
	methods: { // 声明方法，可以通过组件实例访问
		increment: function(){
			this.count++;
		}
	},
	mounted(){ // 声明钩子函数
		console.log('Vue mounted ...');
	}
}
</script>
<template>
	<button @click="increment">count:{{ count }}</button>
</template>
```

### 组合式 API

是 Vue3 提供的一种基于函数的组件编写方式，通过使用函数来组织和复用组件的逻辑。

它提供了一种更灵活、更可组合的方式来编写组件。

```vue
<script setup>
import { ref, onMounted } from 'vue';
const count = ref(0); // 声明响应式变量
function increment(){ // 声明函数
	count.value ++;
}
onMounted(()=>{ // 声明钩子函数
	console.log('Vue Mounted ...');
})
</script>
<template>
	<button @click="increment">count:{{ count }}</button>
</template>
```

`setup`: 是一个标识，告诉 Vue 需要进行一些处理，让我们更简洁的使用组合式API。

`ref()`: 接收一个内部值，返回一个响应式的 ref 对象，此对象只有一个指向内部值的属性 value。

`onMounted()`: 在组合式 API 中的钩子方法，注册一个回调函数，在组件挂在完成后执行。

> [!warning] 注意
> 在 Vue 中的组合式 API 使用时，是没有 `this` 对象的，`this` 对象是 `undifined`。

## 案例

在 Vue 项目中基于组合式 API 完成用户列表数据渲染。

要求在页面加载完成之后，发送异步请求，加载数据，渲染表格。

项目中用到 axios，就要安装 axios 的依赖: `npm install axios`

```vue
<script setup>
// 引入
import { ref, onMounted } from "vue";
import axios from "axios";

// 声明响应式数据
const name = ref("");
const gender = ref("");
const job = ref("");
 
const userList = ref([]);

// 声明函数 - 箭头函数 - await & async
const search = async () => {
  // 基于 axios 发送异步请求，请求服务器端加载数据
  const result = await axios.get(`https://web-server.itheima.net/emps/list?name=${name.value}&gender=${gender.value}&job=${job.value}`);
  userList.value = result.data.data;
}

// 钩子函数
onMounted(() => {
  search();
})

</script>

<template>
  <div id="center">
    姓名: <input type="text" name="name" v-model="name">

    性别:
    <select name="gender" v-model="gender">
      <option value="1">男</option>
      <option value="2">女</option>
    </select>

    职位:
    <select name="job" v-model="job">
      <option value="1">班主任</option>
      <option value="2">讲师</option>
      <option value="3">其他</option>
    </select>

    <input class="btn" type="button" value="查询" @click="search">
  </div>
  
  <table>
    <tr>
      <th>序号</th>
      <th>姓名</th>
      <th>头像</th>
      <th>性别</th>
      <th>职位</th>
      <th>入职时间</th>
      <th>更新时间</th>
    </tr>

    <!-- v-for 用于列表循环渲染元素 -->
    <tr v-for="(user, index) in userList" :key="user.id">
      <td>{{index + 1}}</td>
      <td>{{user.name}}</td>
      <td> <img :src="user.image"> </td>
      <td>
        <span v-if="user.gender == 1">男</span>
        <span v-else-if="user.gender == 2">女</span>
        <span v-else>其他</span>
      </td>
      <td>
        <span v-if="user.job == 1">班主任</span>
        <span v-else-if="user.job == 2">讲师</span>
        <span v-else-if="user.job == 3">学工主管</span>
        <span v-else-if="user.job == 4">教研主管</span>
        <span v-else-if="user.job == 5">咨询师</span>
        <span v-else>其他</span>
      </td>
      <td>{{user.entrydate}}</td>
      <td>{{user.updatetime}}</td>
    </tr>
  </table>
</template>

<style scoped>
  table,th,td {
    border: 1px solid #000;
    border-collapse: collapse;
    line-height: 50px;
    text-align: center;
  }

  #center,table {
    width: 60%;
    margin: auto;
  }

  #center {
    margin-bottom: 20px;
  }

  img {
    width: 50px;
  }

  input,select {
    width: 17%;
    padding: 10px;
    margin-right: 30px;
    border: 1px solid #ccc;
    border-radius: 4px;
  }

  .btn {
    background-color: #ccc;
  }
</style>
```

# Element Plus

## 快速入门

element官网: https://element-plus.org/zh-CN/

准备工作:
1. 创建 vue 项目
2. 参照官方文档，安装 Element Plus 组件库(在当前工程的目录下): 
   `npm install element-plus@2.4.4 --save`
   - `@2.4.4`: 指定下载版本，未指定则默认下载最新版。
   - `--save`: 表示将 element-plus 自动加入 `package.json` 文件中。
3. `main.js` 中引入 Element Plus 组件库(参照官方文档）
   ```js
	import { createApp } from 'vue'

	// 引入 element-plus
	import ElementPlus from 'element-plus'
	import 'element-plus/dist/index.css'

	import App from './App.vue' 

	createApp(App).use(ElementPlus).mount('#app')
   ```

制作组件: 访问 Element官方文档，复制组件代码，调整。

## 常见组件

链接: https://element-plus.org/zh-CN/component/overview

### 表格组件

https://element-plus.org/zh-CN/component/table

### 分页条组件

https://element-plus.org/zh-CN/component/pagination

### 对话框组件

https://element-plus.org/zh-CN/component/dialog

### 表单组件

https://element-plus.org/zh-CN/component/form

## 将组件文字改为中文

https://element-plus.org/zh-CN/guide/i18n

Element Plus 模式使用英文，通过 `main.js` 配置实现中文。

```js
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'

app.use(ElementPlus, {
  locale: zhCn,
})
```

# Vue Router

Vue 的官方路由。为 Vue 提供富有表现力、可配置的、方便的路由。

Vue 中的路由: *路径* 与 *组件* 的对应关系。

- Router 实例: 路由实例，基于 `createRouter` 函数创建，维护了应用的路由信息。
- `<router-link>`: 路由链接组件，浏览器会解析成 `<a>`。
- `<router-view>`: 动态视图组件，用来渲染展示与路由路径对应的组件。

![Vue_Router_01](img/Vue_Router_01.svg)

```vue
<script setup>

</script>

<template>
  <div class="common-layout">
    <el-container>
      <!-- Header 区域 -->
      <el-header class="header">
        <span class="title">Tlias智能学习辅助系统</span>
        <span class="right_tool">
          <a href="">
            <el-icon><EditPen /></el-icon> 修改密码 &nbsp;&nbsp;&nbsp; | &nbsp;&nbsp;&nbsp;
          </a>
          <a href="">
            <el-icon><SwitchButton /></el-icon> 退出登录
          </a>
        </span>
      </el-header>
      
      <el-container>
        <!-- 左侧菜单栏 -->
        <el-menu router> <!-- 开启menu菜单的路由功能 路径为 index属性的值 -->
          <!-- 首页菜单 -->
          <el-menu-item index="/index">
            <el-icon><Promotion /></el-icon> 首页
          </el-menu-item>
          
          ...
          
        </el-menu>
        
        <el-main>
          <router-view></router-view>  <!-- 设置动态视图 -->
        </el-main>
      </el-container>
      
    </el-container>
  </div>
</template>

<style scoped>
...
</style>

```

`/src/router/index.js` 设置 Router 路由:

```js
import { createRouter, createWebHistory } from 'vue-router'

import IndexView from '@/views/index/index.vue'
import ClazzView from '@/views/clazz/index.vue'
import DeptView from '@/views/dept/index.vue'
import EmpView from '@/views/emp/index.vue'
import LogView from '@/views/log/index.vue'
import StuView from '@/views/stu/index.vue'
import EmpReportView from '@/views/report/emp/index.vue'
import StuReportView from '@/views/report/stu/index.vue'
import LayoutView from '@/views/layout/index.vue'
import LoginView from '@/views/login/index.vue'


const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {path: '/index', name: 'index', component: IndexView},
    {path: '/clazz', name: 'clazz', component: ClazzView},
    {path: '/dept', name: 'dept', component: DeptView},
    {path: '/emp', name: 'emp', component: EmpView},
    {path: '/log', name: 'log', component: LogView},
    {path: '/stu', name: 'stu', component: StuView},
    {path: '/report/emp', name: 'empReport', component: EmpReportView},
    {path: '/report/stu', name: 'stuReport', component: StuReportView},
    {path: '/login', name: 'login', component: LoginView},

  ]
})

export default router
```

## 嵌套路由

将 `App.vue` 修改为如下:

```vue
<script setup>

</script>

<template>
  <router-view></router-view>  <!-- 将整个页面交给 Vue Router 来控制 -->
</template>

<style scoped>

</style>

```

`/src/router/index.vue` 配置如下:

```js
import { createRouter, createWebHistory } from 'vue-router'

import IndexView from '@/views/index/index.vue'
import ClazzView from '@/views/clazz/index.vue'
import DeptView from '@/views/dept/index.vue'
import EmpView from '@/views/emp/index.vue'
import LogView from '@/views/log/index.vue'
import StuView from '@/views/stu/index.vue'
import EmpReportView from '@/views/report/emp/index.vue'
import StuReportView from '@/views/report/stu/index.vue'
import LayoutView from '@/views/layout/index.vue'
import LoginView from '@/views/login/index.vue'


const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [ // 进行嵌套路由配置，设置 App.vue 中的 <router-view> 展示的内容
    {
      path: '/', // 匹配所有 '/' 开头的路径
      name: '',
      component: LayoutView, // 展示 LayoutView 组件
      redirect: '/index', // 如果路径为 '/' 没有后缀则重定向至 '/index'
      children: [ // 设置 LayoutView 组件中 <router-view> 展示的内容
        {path: 'index', name: 'index', component: IndexView}, // 匹配对应路径，即展示组件
        {path: 'clazz', name: 'clazz', component: ClazzView},
        {path: 'dept', name: 'dept', component: DeptView},
        {path: 'emp', name: 'emp', component: EmpView},
        {path: 'log', name: 'log', component: LogView},
        {path: 'stu', name: 'stu', component: StuView},
        {path: 'report/emp', name: 'empReport', component: EmpReportView},
        {path: 'report/stu', name: 'stuReport', component: StuReportView},
      ]
    },
    // 匹配 '/login' 路径，设置 LayoutView 组件中 <router-view> 展示的内容为 LoginView 组件
    {path: '/login', name: 'login', component: LoginView}, 

  ]
})

export default router
```
```

# 项目打包部署

## 打包

在项目文件夹下执行 `npm run build` 命令进行打包。

在项目的根目录下产生的 `dist` 文件夹，即为打包好的文件。

## 部署(Nginx)

Nginx 是一款轻量级的 Web 服务器/反向代理服务器及电子邮件(IMAP/POP3)代理服务器。

其特点是占有内存少，并发能力强，在各大互联网公司都有广泛的使用。

官网: https://nginx.org/

```
Nginx/
├── conf/               # 配置文件目录
├── contrib/            
├── docs/               
├── html/               # 静态资源文件存放目录(html、CSS、JS)
├── logs/               # 日志文件存放目录
├── temp/               # 临时文件存放目录
└── nginx.exe           # 可执行文件
```

将前面打包得到的 `dist` *文件夹下*的内容粘贴入 `heml`。(不包含 `dist` 文件夹自身)

### 配置反向代理

```nginx.conf
worker_processes  1;

events {
    worker_connections  1024;
}

http {
    include       mime.types;
    default_type  application/octet-stream;
    sendfile        on;

    server {
        listen       80;
        server_name  localhost;

        location / {
            root   html;
            index  index.html index.htm;
        }

		# 通过该段将 /api 的路由转向 8080 端口
        location ^~ /api {
            rewrite ^/api/(.*)$ /$1 break;
            proxy_pass http://localhost:8080;
        }

        error_page   500 502 503 504  /50x.html;
        location = /50x.html {
            root   html;
        }
    }
}
```

修改配置文件后，终端进入 nginx 的根目录，重新加载配置文件。

启动 Nginx 服务器: `nginx.exe`

停止 Nginx 服务器: `nginx.exe -s stop`

重新加载配置文件: `nginx.exe -s reload`
