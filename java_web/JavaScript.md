# 核心语法

## 引入方式

- 内部脚本: 将 JS 代码定义在 HTML 页面中
	- JavaScript 代码必须位于 `<script></script>` 标签之间
	- 在 HTML 文档中，可以在任何地方，放置任意数量的 `<script>`
	- 一般把脚本置于 `<body>` 元素的底部，改善显示速度
- 外部脚本: 将 JS 代码定义在外部 JS 文件中，然后引入到 HTML 页面中
  `<script src="js/demo.js"></script>`

书写规范: 结束符 `;` 要么都加，要么都不加。

## 基础语法

### 变量&常量

JS 中使用 `let` 关键词来声明变量(*弱类型*语言，变量可以存放不同类型的值)。

变量需要遵循如下规范:
- 执行用 字母、数字、下划线`_`、美元符`$` 组成，且数字不能开头
- 变量名严格区分大小写
- 不能使用关键字，如 `let` `var` `if` `for` 等

JS 中用 `const` 关键字来声明变量。

一旦声明，常量的值就不能改变(不能重新赋值)。

```js
// 变量
let a = 20;
a = "Hello";
alert(a); // 弹出提示框

// 常量
const PI = 3.14;
console.log(PI); // 输出到控制台
// document.write(PI); // 输出到 body 区域
```

### 数据类型

JavaScript 的数据类型分为: *基本数据类型* 和 *引用数据类型*(对象)。

基本数据类型:
- `number`: 数字。整数、小数、NaN(Not a Number)
- `boolean`: 布尔
- `null`: 对象为空
- `undefined`: 当声明的变量为初始化时，该变量的默认值是 `undefined`
- `string`: 字符串。单引号、双引号、反引号皆可。

使用 `typeof` 运算符可以获取数据类型。

```js
let a = 20;
alert(typeof a);
```

### 模版字符串语法

使用反引号 \` \` 引起来的内容为模版字符串，可以和变量进行拼接。

拼接变量时，使用 `${}` 包裹变量。

```js
let name = 'Tom';
let age = 18;
console.log(`大家好，我的名字叫 ${name}，今年 ${age} 岁`);
```

### 函数

函数(function) 是被设计用来执行特定任务的代码块，方便程序的封装复用。

JavaScript 中的函数通过 `function` 关键字进行定义。

```js
function functionName(arg1, arg2...){
	//code
}
```

```js
function add(a, b){
	return a + b;
}

let result = add(10, 20);
alert(result);
```


> [!warning] 注意
> 由于JS时弱类型语言，形参、返回值都不需要指定类型。
> 
> 在调用函数时，实参个数与形参个数可以不一致，但建议一致。

### 匿名函数

匿名函数时一种没有名称的函数，可以通过两种方式定义: 函数表达式、箭头函数

**函数表达式**

```js
  let add = function(a, b){
      return a + b;
  }
```

**箭头函数**

```js
let result = (a, b) => {
	return a + b;
}
```

### 自定义对象

定义格式:

```js
let 对象名 = {
	属性名1: 属性值1,
	属性名2: 属性值2,
	属性名3: 属性值3,
	
	方法名: function(形参列表){
		// code
	}
	// 或
	方法名(形参列表){
		// code
	}
}
```

调用格式:

```
对象名.属性名;
对象名.方法名();
```

```js
console.log(user.name);
user.sing();
```

> [!warning] 注意
> 在自定义对象中的创建的方法时尽量不要使用 *箭头函数* 的方式创建。
> 
> ```js
> let user = {
> 	name: 'Tom',
> 	age: 18,
> 	sing: () => { // 在箭头函数中，this 并不指向当前对象，指向当前对象的父级对象(不推荐)
> 		alert(this + 'abc');
> 	}
> }
> ```
> 
> 建议使用另一种方式创建方法。

### json

概念: JavaScript Object Notation，JavaScript 对象标记法(JS对象标记法书写的 *文本*)。

由于其语法简单，层次结构鲜明，现多用于作为 *数据载体*，在网络中进行数据传输。

JavaScript:

```js
{
	name: "Tom",
	age: 20,
	gender: "男"
}
```

Json:

```json
{
	"name": "Tom",
	"age": 20,
	"gender": "男"
}
```

JavaScript -> Json: `JSON.stringify(..)`

Json -> JavaScript: `JSON.parse(..)`

```js
let person = {
	name: 'itcast',
	age: 18,
	gender: '男'
}

alert(JSON.stringify(person)); // js对象 --> json 字符串

let personJson = '{"name": "x_yeyue", "age": 18}';
alert(JSON.parse(personJson).name);
```

## DOM

Document Object Model 文档对象模型。

将标记语言的各个部分封装为对应的对象:
- Document: 整个文档对象
- Element: 元素对象
- Attribute: 属性对象
- Text: 文本对象
- Comment: 注释对象

JavaScript 通过 DOM，就能够对 HTML 记下你那个操作:
- 改变 HTML 元素内容
- 改变 HTML 元素样式(CSS)
- 对 HTML DOM 事件做出反应
- 添加和删除 HTML 元素

### DOM操作

DOM 操作核心思想: 将网页中所有的元素当做对象来处理。

操作步骤: 
- 获取要操作的 DOM 元素对象
- 操作 DOM 对象的属性或方法

获取 DOM 对象
- 根据 CSS 选择器来获取 DOM 元素，获取匹配到的第一个元素: 
  `document.querySelector('选择器')` `#sid .txt span`
- 根据CSS选择器来获取 DOM 元素，获取匹配到的所有元素:
  `document.querySelectorAll('选择器')`
  注意: 得到的是一个 `NodeList` 结点集合，是一个伪数组(有长度，有索引的数组)

```html
<body>

	<h1 id = "title1">11111</h1>
	<h1>22222</h1>
	<h1>33333</h1>
	
	<script>
		// let h1 = document.querySelector('#title1'); 
		let h1 = document.querySelector('h1'); // 获取第一个 h1 标签
		
		let hs = document.querySelectroAll('h1');
		
		hs[0].innerHTML = '修改后的文本内容';
	</script>

</body>
```

# 事件监听

事件: HTML 事件是发生在 HTML 元素上的 *事情*。如:
- 按钮被点击
- 鼠标移动到元素上
- 按下键盘按钮

事件监听: JavaScript 可以在事件触发时，就立即调用一个函数做出相应，也称为 **事件绑定** 或 **注册事件**。

## 基础语法

语法: `事件源.addEventListener('事件类型', 事件触发执行的函数)`

事件监听三要素
- **事件源**: 哪个 DOM 元素触发了事件，要获取 DOM 元素
- **事件类型**: 用什么方式触发，比如: 鼠标单击 click
- **事件触发执行的函数**: 要做什么

```html
<input id="btn" type="button" value="点我一下试试">

<script>
	document.querySelector('#btn').addEventListener('click', ()=>{
		alert('试试就试试');
	})
</script>
```

早期版本写法: `事件源.on事件 = function(){...}`

区别: on方法会被覆盖，`addEventListener` 方法可以绑定多次，拥有更多特性，推荐使用。

## 常见事件

鼠标事件:
- `click`: 鼠标点击
- `mouseenter`: 鼠标移入
- `mouseLeave`: 鼠标移除

键盘事件:
- `keydown`: 键盘按下触发
- `keyup`: 键盘抬起触发

焦点事件:
- `focus`: 获得焦点触发
- `blur`: 失去焦点触发

表单事件:
- `input`: 用户输入时触发
- `submit`: 表单提交时触发

## JS模块化

将 HTML 中的 JavaScript 代码已到单独的 `.js` 文件夹中后，通过 `<script src="js/demo.js" type="module"></script>` 重新引入 HTML 文件中。

在 JS文件 中引入其他 JS 的方法: `import {方法名} from "./utils.js"`

同时要求被引入的方法在该文件中被暴露 `export`:

```js
export function printLog(msg){
	console.log(msg);
}
```