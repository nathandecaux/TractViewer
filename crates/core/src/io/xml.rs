//! Minimal XML tree parser (elements, attributes, text), enough for VTP and Anima .mcm files.

#[derive(Debug, Default, Clone)]
pub struct Element {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Element>,
    pub text: String,
}

impl Element {
    pub fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
    }
    pub fn child(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.name == name)
    }
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.children.iter().filter(move |c| c.name == name)
    }
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

/// Parse a document and return its root element.
pub fn parse(s: &str) -> Result<Element, String> {
    let b = s.as_bytes();
    let mut stack: Vec<Element> = vec![Element { name: "#document".into(), ..Default::default() }];
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'<' {
            if s[i..].starts_with("<?") {
                i = s[i..].find("?>").map(|e| i + e + 2).ok_or("XML: unterminated <?")?;
            } else if s[i..].starts_with("<!--") {
                i = s[i..].find("-->").map(|e| i + e + 3).ok_or("XML: unterminated comment")?;
            } else if s[i..].starts_with("<![CDATA[") {
                let e = s[i..].find("]]>").map(|e| i + e).ok_or("XML: unterminated CDATA")?;
                stack.last_mut().unwrap().text.push_str(&s[i + 9..e]);
                i = e + 3;
            } else if s[i..].starts_with("<!") {
                i = s[i..].find('>').map(|e| i + e + 1).ok_or("XML: unterminated <!")?;
            } else if s[i..].starts_with("</") {
                let e = s[i..].find('>').map(|e| i + e).ok_or("XML: unterminated end tag")?;
                let el = stack.pop().ok_or("XML: unbalanced")?;
                if stack.is_empty() {
                    return Err("XML: unbalanced end tag".into());
                }
                stack.last_mut().unwrap().children.push(el);
                i = e + 1;
            } else {
                // start tag; find '>' outside quotes
                let mut j = i + 1;
                let mut q: Option<u8> = None;
                while j < b.len() {
                    match (q, b[j]) {
                        (None, b'"') | (None, b'\'') => q = Some(b[j]),
                        (Some(c), x) if c == x => q = None,
                        (None, b'>') => break,
                        _ => {}
                    }
                    j += 1;
                }
                if j >= b.len() {
                    return Err("XML: unterminated tag".into());
                }
                let self_close = b[j - 1] == b'/';
                let inner = &s[i + 1..if self_close { j - 1 } else { j }];
                let el = parse_tag(inner)?;
                if self_close {
                    stack.last_mut().unwrap().children.push(el);
                } else {
                    stack.push(el);
                }
                i = j + 1;
            }
        } else {
            let e = s[i..].find('<').map(|e| i + e).unwrap_or(b.len());
            let t = &s[i..e];
            if !t.trim().is_empty() {
                stack.last_mut().unwrap().text.push_str(&unescape(t));
            }
            i = e;
        }
    }
    // Close unterminated elements (e.g. a document cut before its appended data).
    while stack.len() > 1 {
        let el = stack.pop().unwrap();
        stack.last_mut().unwrap().children.push(el);
    }
    let doc = stack.pop().unwrap();
    doc.children.into_iter().next().ok_or_else(|| "XML: empty document".to_string())
}

fn parse_tag(inner: &str) -> Result<Element, String> {
    let inner = inner.trim();
    let name_end = inner.find(|c: char| c.is_whitespace()).unwrap_or(inner.len());
    let mut el = Element { name: inner[..name_end].to_string(), ..Default::default() };
    let mut rest = &inner[name_end..];
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let eq = rest.find('=').ok_or_else(|| format!("XML: bad attribute in <{}>", el.name))?;
        let key = rest[..eq].trim().to_string();
        rest = rest[eq + 1..].trim_start();
        let quote = rest.chars().next().ok_or("XML: missing attribute value")?;
        if quote != '"' && quote != '\'' {
            return Err("XML: unquoted attribute".into());
        }
        let end = rest[1..].find(quote).ok_or("XML: unterminated attribute")? + 1;
        el.attrs.push((key, unescape(&rest[1..end])));
        rest = &rest[end + 1..];
    }
    Ok(el)
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_simple() {
        let r = super::parse("<?xml version=\"1.0\"?><A x='1'><B>hi</B><C y=\"a&gt;b\"/></A>").unwrap();
        assert_eq!(r.name, "A");
        assert_eq!(r.attr("x"), Some("1"));
        assert_eq!(r.child("B").unwrap().text, "hi");
        assert_eq!(r.child("C").unwrap().attr("y"), Some("a>b"));
    }
}
